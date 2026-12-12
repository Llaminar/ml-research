/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-!
# Movement under unknown and geometric lifetimes

Rent is counterfactual excess service. The continuous convention charges rent up
to the crossing, including a terminal crossing. For reversible moves we distinguish
divisible service from the standard revealed-task convention. A completed histogram
cannot retroactively change the placement that served it.
-/

namespace MLResearch.RebalancerOnlineSkiRentalAndBellmanStopping

noncomputable section

open Finset

section Rental

variable {C θ G : ℝ}

/-- Clairvoyance chooses between all rent and one immediate purchase. -/
def optCost (G C : ℝ) : ℝ := min G C

/-- A continuous threshold purchases even on equality. -/
def algCost (θ G C : ℝ) : ℝ := if G < θ then G else θ + C

/-- Worst factor at the terminal crossing. -/
def ratio (θ C : ℝ) : ℝ := (θ + C) / min θ C

/-- The bound holds also on zero demand. The positive crossing attains it. -/
theorem threshold_exact (hθ : 0 < θ) (hC : 0 < C) (hG : 0 ≤ G) :
    algCost θ G C ≤ ratio θ C * optCost G C ∧
    algCost θ θ C / optCost θ C = ratio θ C := by
  have hm := lt_min hθ hC
  have he : ratio θ C * min θ C = θ + C := div_mul_cancel₀ _ hm.ne'
  have hr : 1 ≤ ratio θ C := (le_div_iff₀ hm).mpr (by linarith [min_le_left θ C])
  refine ⟨?_, by simp [algCost, optCost, ratio]⟩
  unfold algCost optCost
  split
  · rcases le_total G C with h | h
    · rw [min_eq_left h]
      exact le_mul_of_one_le_left hG hr
    · rw [min_eq_right h]
      exact le_trans (by linarith : G ≤ ratio θ C * min θ C)
        (mul_le_mul_of_nonneg_left (min_le_right _ _) (by linarith))
  · rw [← he]
    exact mul_le_mul_of_nonneg_left (min_le_min (by linarith) le_rfl) (by linarith)

/-- Renting to break-even gives a factor of two without an additive term. -/
theorem break_even_two (hC : 0 < C) (hG : 0 ≤ G) :
    algCost C G C ≤ 2 * optCost G C := by
  have h : ratio C C = 2 := by
    rw [ratio, min_self, div_eq_iff hC.ne']
    ring
  simpa [h] using (threshold_exact hC hC hG).1

/-- The adversary can stop exactly at every finite positive deterministic threshold. -/
theorem threshold_lower (hθ : 0 < θ) (hC : 0 < C) :
    ∃ G > 0, 0 < optCost G C ∧ 2 * optCost G C ≤ algCost θ G C ∧
      (θ ≠ C → 2 * optCost G C < algCost θ G C) := by
  refine ⟨θ, hθ, lt_min hθ hC, ?_⟩
  simp only [optCost, algCost, lt_self_iff_false, ite_false]
  rcases le_total θ C with h | h
  · rw [min_eq_left h]
    exact ⟨by linarith, fun hn => by linarith [lt_of_le_of_ne h hn]⟩
  · rw [min_eq_right h]
    exact ⟨by linarith, fun hn => by linarith [lt_of_le_of_ne h (Ne.symm hn)]⟩

/-- Break-even is the unique minimizer among positive thresholds. -/
theorem minimax_unique (hθ : 0 < θ) (hC : 0 < C) :
    (∀ G ≥ 0, algCost θ G C ≤ 2 * optCost G C) ↔ θ = C := by
  constructor
  · intro h
    by_contra hn
    obtain ⟨x, hx, _, _, hs⟩ := threshold_lower hθ hC
    exact (hs hn).not_ge (h x hx.le)
  · rintro rfl
    exact fun _ => break_even_two hθ

/-- Post-service purchase at the first crossing. Only the last increment can overshoot. -/
theorem window_overshoot {prefixCost g bound : ℝ} (hp : prefixCost < C)
    (hc : C ≤ prefixCost + g) (hg : g ≤ bound) (ht : prefixCost + g ≤ G) :
    prefixCost + g + C ≤ 2 * optCost G C + bound := by
  rw [optCost, min_eq_right (hc.trans ht)]
  linarith

/-- Buy before serving request B. -/
def unitCost (B T : ℕ) : ℝ := if T < B then T else 2 * (B : ℝ) - 1

/-- The discrete unit-price bound holds for every horizon, with equality at B. -/
theorem unit_exact (B T : ℕ) (hB : 0 < B) :
    let r := (2 * (B : ℝ) - 1) / B
    unitCost B T ≤ r * optCost T B ∧ unitCost B B / optCost B B = r ∧
      r = 2 - 1 / B ∧ r < 2 := by
  have hb : (1 : ℝ) ≤ B := by exact_mod_cast hB
  have hp : (0 : ℝ) < B := by positivity
  dsimp
  refine ⟨?_, by simp [unitCost, optCost], by field_simp, (div_lt_iff₀ hp).mpr (by linarith)⟩
  unfold unitCost optCost
  split
  · rename_i ht
    rw [min_eq_left (by exact_mod_cast ht.le : (T : ℝ) ≤ B)]
    exact le_mul_of_one_le_left (by positivity) ((le_div_iff₀ hp).mpr (by linarith))
  · rename_i ht
    rw [min_eq_right (by exact_mod_cast le_of_not_gt ht : (B : ℝ) ≤ T),
      div_mul_cancel₀ _ hp.ne']

/-- Density on the support [0,C]. -/
def density (C x : ℝ) : ℝ := Real.exp (x / C) / ((Real.exp 1 - 1) * C)

private theorem density_integral (hC : 0 < C) (a b : ℝ) :
    (∫ x in a..b, density C x) =
      Real.exp (b / C) / (Real.exp 1 - 1) - Real.exp (a / C) / (Real.exp 1 - 1) := by
  have hd (x : ℝ) : HasDerivAt (fun y => Real.exp (y / C) / (Real.exp 1 - 1))
      (density C x) x := by
    convert (((hasDerivAt_id' x).div_const C).exp.div_const (Real.exp 1 - 1)) using 1
    unfold density
    field_simp
  have hc : Continuous (density C) := by unfold density; fun_prop
  exact intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x _ => hd x)
    (hc.intervalIntegrable ..)

/-- The exponential law is positive and has total mass one. -/
theorem density_normalized (hC : 0 < C) :
    (∀ x, 0 < density C x) ∧ (∫ x in (0 : ℝ)..C, density C x) = 1 := by
  have he : 0 < Real.exp 1 - 1 := sub_pos.mpr (Real.one_lt_exp_iff.mpr one_pos)
  refine ⟨fun x => by unfold density; positivity, ?_⟩
  rw [density_integral hC, div_self hC.ne', zero_div, Real.exp_zero, ← sub_div,
    div_self he.ne']

/-- Split the expectation at the smaller of demand and the support endpoint. -/
def expectedCost (G C : ℝ) : ℝ :=
  (∫ x in (0 : ℝ)..min G C, (x + C) * density C x) +
    G * (∫ x in min G C..C, density C x)

/-- The expected ratio is constant over all positive horizons. -/
theorem exponential_exact (hC : 0 < C) (hG : 0 ≤ G) :
    expectedCost G C = Real.exp 1 / (Real.exp 1 - 1) * optCost G C := by
  have hd (x : ℝ) : HasDerivAt (fun y => y * Real.exp (y / C) / (Real.exp 1 - 1))
      ((x + C) * density C x) x := by
    convert (((hasDerivAt_id' x).mul ((hasDerivAt_id' x).div_const C).exp).div_const
      (Real.exp 1 - 1)) using 1
    unfold density
    field_simp
    ring
  have hc : Continuous (fun x => (x + C) * density C x) := by unfold density; fun_prop
  have hi := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := 0) (b := min G C)
    (fun x _ => hd x) (hc.intervalIntegrable ..)
  have hm : min G C ∈ Set.Icc (0 : ℝ) C := ⟨le_min hG hC.le, min_le_right _ _⟩
  rw [expectedCost, hi, density_integral hC, div_self hC.ne', optCost]
  rcases hm.2.eq_or_lt with h | h
  · rw [h, div_self hC.ne']
    ring
  · rw [min_eq_left (le_of_not_ge (fun hh => h.ne (min_eq_right hh)))]
    ring

/-- Random thresholds strictly improve on two for an oblivious horizon. -/
theorem exponential_lt_two : Real.exp 1 / (Real.exp 1 - 1) < 2 := by
  have h := Real.add_one_lt_exp (x := 1) one_ne_zero
  exact (div_lt_iff₀ (by linarith : 0 < Real.exp 1 - 1)).mpr (by linarith)

/-- A strict extrapolation test followed by an immediate stop wastes more than H-fold
including the already served window. -/
theorem extrapolation_terminal (hC : 0 < C) {H : ℝ} (hH : 2 ≤ H) :
    ∃ g > 0, g * H > C ∧ g + C > H * optCost g C := by
  have hp : 0 < H - 1 / 2 := by linarith
  let g := C / (H - 1 / 2)
  have hg : 0 < g := div_pos hC hp
  have he : g * (H - 1 / 2) = C := div_mul_cancel₀ _ hp.ne'
  refine ⟨g, hg, by nlinarith, ?_⟩
  unfold optCost
  linarith [mul_le_mul_of_nonneg_left (min_le_left g C) (by linarith : 0 ≤ H)]

/-- One-way extrapolation from the last completed window, without accumulating credit. -/
def extrapolate (H C : ℝ) : List ℝ → ℝ
  | [] => 0
  | g :: gs => g + if C < g * H then C else extrapolate H C gs

/-- Even at fixed H, repeated subthreshold windows lose arbitrarily many purchases. -/
theorem extrapolation_unbounded (hC : 0 < C) {H : ℝ} (hH : 0 < H) (K : ℝ) :
    ∃ gs : List ℝ, gs.sum ≥ C ∧ extrapolate H C gs > K * optCost gs.sum C := by
  let g := C / H
  have hg : 0 < g := div_pos hC hH
  have he : g * H = C := div_mul_cancel₀ _ hH.ne'
  have h (n : ℕ) : extrapolate H C (List.replicate n g) = n * g := by
    induction n with
    | zero => simp [extrapolate]
    | succ n ih =>
      simp only [List.replicate_succ, extrapolate, he, lt_self_iff_false, ite_false,
        ih, Nat.cast_succ]
      ring
  obtain ⟨n, hn⟩ := exists_nat_gt (max C (K * C) / g)
  obtain ⟨hn₁, hn₂⟩ := max_lt_iff.mp ((div_lt_iff₀ hg).mp hn)
  refine ⟨List.replicate n g, ?_⟩
  rw [List.sum_replicate, nsmul_eq_mul, h, optCost, min_eq_right hn₁.le]
  exact ⟨hn₁.le, hn₂⟩

end Rental

section Reversible

variable {R C : ℝ} {f : ℕ → Bool → ℝ}

/-- False denotes A. Moving either way costs R. -/
def distance (R : ℝ) (s u : Bool) : ℝ := if s = u then 0 else R

/-- Extended work includes a possible move after service to the specified endpoint. -/
def work (R : ℝ) (f : ℕ → Bool → ℝ) : ℕ → Bool → ℝ
  | 0, s => distance R false s
  | n + 1, s => min (work R f n s + f n s) (work R f n (!s) + f n (!s) + R)

/-- Cost of an arbitrary trajectory of n service locations followed by a final endpoint. -/
def pathCost (R : ℝ) (f : ℕ → Bool → ℝ) : (n : ℕ) → (Fin n → Bool) → Bool → ℝ
  | 0, _, s => distance R false s
  | n + 1, p, s =>
    let u := p (Fin.last n)
    pathCost R f n (fun i => p i.castSucc) u + f n u + distance R u s

/-- Free choice of final endpoint. -/
def offline (R : ℝ) (f : ℕ → Bool → ℝ) (n : ℕ) : ℝ :=
  min (work R f n false) (work R f n true)

private theorem endpoint_exact (R : ℝ) (f : ℕ → Bool → ℝ) (n : ℕ) (s : Bool) :
    IsLeast (Set.range fun p => pathCost R f n p s) (work R f n s) := by
  induction n generalizing s with
  | zero =>
    exact ⟨⟨fun _ => false, rfl⟩, by rintro _ ⟨_, rfl⟩; exact le_rfl⟩
  | succ n ih =>
    have realize (u : Bool) :
        work R f n u + f n u + distance R u s ∈
          Set.range (fun p => pathCost R f (n + 1) p s) := by
      obtain ⟨p, hp⟩ := (ih u).1
      refine ⟨Fin.snoc (α := fun _ => Bool) p u, ?_⟩
      simp [pathCost, hp]
    rw [work]
    constructor
    · rcases le_total (work R f n s + f n s) (work R f n (!s) + f n (!s) + R) with h | h
      · rw [min_eq_left h]
        simpa [distance] using realize s
      · rw [min_eq_right h]
        simpa [distance] using realize (!s)
    · rintro _ ⟨p, rfl⟩
      dsimp only [pathCost]
      have h := (ih (p (Fin.last n))).2
        (Set.mem_range_self (f := fun q => pathCost R f n q (p (Fin.last n)))
          (fun i => p i.castSucc))
      cases s <;> cases hu : p (Fin.last n) <;> rw [hu] at h <;>
        simp [distance, h]

/-- The DP minimum is attained and lower-bounds every trajectory. -/
theorem offline_exact (R : ℝ) (f : ℕ → Bool → ℝ) (n : ℕ) :
    IsLeast (Set.range fun p : (Fin n → Bool) × Bool => pathCost R f n p.1 p.2)
      (offline R f n) := by
  unfold offline
  constructor
  · obtain ⟨p, hp⟩ := (endpoint_exact R f n false).1
    obtain ⟨q, hq⟩ := (endpoint_exact R f n true).1
    rcases le_total (work R f n false) (work R f n true) with h | h
    · exact ⟨(p, false), hp.trans (min_eq_left h).symm⟩
    · exact ⟨(q, true), hq.trans (min_eq_right h).symm⟩
  · rintro _ ⟨⟨p, s⟩, rfl⟩
    have h := (endpoint_exact R f n s).2 ⟨p, rfl⟩
    cases s
    · exact min_le_of_left_le h
    · exact min_le_of_right_le h

private theorem work_le (hR : 0 ≤ R) (f : ℕ → Bool → ℝ) (n : ℕ) (s : Bool) :
    work R f n s ≤ work R f n (!s) + R := by
  cases n with
  | zero =>
    cases s <;> simp [work, distance]
    linarith
  | succ n =>
    simp only [work, Bool.not_not, ← min_add_add_right, le_min_iff]
    exact ⟨min_le_right _ _, min_le_of_left_le (by linarith)⟩

/-- The extended offline work is R-Lipschitz even for signed service costs. -/
theorem work_lipschitz (hR : 0 ≤ R) (f : ℕ → Bool → ℝ) (n : ℕ) :
    |work R f n false - work R f n true| ≤ R := by
  rw [abs_le]
  have ha := work_le hR f n false
  have hb := work_le hR f n true
  simp only [Bool.not_false, Bool.not_true] at ha hb
  constructor <;> linarith

/-- Projection to the symmetric interval of radius R. -/
def clip (R x : ℝ) : ℝ := max (-R) (min R x)

/-- Subtracting the two minima gives signed saturated addition. -/
theorem clip_identity (hR : 0 ≤ R) (x y : ℝ) :
    min x (y + R) - min y (x + R) = clip R (x - y) := by
  unfold clip
  rcases le_total (y + R) x with h | h
  · rw [min_eq_right h, min_eq_left (by linarith : y ≤ x + R),
      min_eq_left (by linarith : R ≤ x - y), max_eq_right (by linarith : -R ≤ R)]
    ring
  · rw [min_eq_left h, min_eq_right (by linarith : x - y ≤ R)]
    rcases le_total (x + R) y with k | k
    · rw [min_eq_right k, max_eq_left (by linarith : x - y ≤ -R)]
      ring
    · rw [min_eq_left k, max_eq_right (by linarith : -R ≤ x - y)]

/-- One real of persistent credit, a placement bit, and an accounting field. -/
structure Account where
  /-- True means B. -/
  side : Bool
  /-- Signed work difference. -/
  delta : ℝ
  /-- Cumulative service and movement. -/
  paid : ℝ

/-- Express signed credit from the incumbent's perspective. -/
def orient (s : Bool) (x : ℝ) : ℝ := if s then -x else x

/-- Charge the target's service on a revealed task. In divisible mode also pay
the differential up to the instant of crossing. Never reset the signed difference. -/
def advance (R C : ℝ) (divisible : Bool) (p : Account) (c : Bool → ℝ) : Account :=
  let d := clip R (p.delta + c false - c true)
  if orient p.side d = R then
    ⟨!p.side, d, p.paid + c (!p.side) + C +
      (if divisible then R - orient p.side p.delta else 0)⟩
  else
    ⟨p.side, d, p.paid + c p.side⟩

/-- WFA uses R = C. Radius C/2 implements reflected incumbent credit of width C. -/
def run (R C : ℝ) (divisible : Bool) (f : ℕ → Bool → ℝ) : ℕ → Account
  | 0 => ⟨false, -R, 0⟩
  | n + 1 => advance R C divisible (run R C divisible f n) (f n)

private theorem next_delta (R C : ℝ) (m : Bool) (f : ℕ → Bool → ℝ) (n : ℕ) :
    (run R C m f (n + 1)).delta =
      clip R ((run R C m f n).delta + f n false - f n true) := by
  dsimp only [run, advance]
  split_ifs <;> rfl

/-- The scalar is exactly the offline work difference after any number of tasks. -/
theorem signed_credit (hR : 0 ≤ R) (C : ℝ) (m : Bool) (f : ℕ → Bool → ℝ) (n : ℕ) :
    (run R C m f n).delta = work R f n false - work R f n true := by
  induction n with
  | zero => simp [run, work, distance]
  | succ n ih =>
    rw [next_delta, ih, work, work]
    simp only [Bool.not_false, Bool.not_true, clip_identity hR]
    congr 1
    ring

private theorem oriented_work (hR : 0 ≤ R) (C : ℝ) (m s : Bool) (f : ℕ → Bool → ℝ)
    (n : ℕ) : orient s (run R C m f n).delta = work R f n s - work R f n (!s) := by
  rw [signed_credit hR]
  cases s <;> simp [orient]

private theorem move_budget {x y a b k : ℝ} (hR : 0 < R) (hk : 0 ≤ k)
    (he : k * R = R + C) (hb : 0 ≤ b) (hx : x ≤ y + R)
    (hit : min (x + a) (y + b + R) - min (y + b) (x + a + R) = R) (m : Bool) :
    x + k * y + b + C + (if m then R - (x - y) else 0) ≤
      min (y + b) (x + a + R) + k * min (x + a) (y + b + R) := by
  have ha := min_le_left (x + a) (y + b + R)
  have hy : y + b ≤ x + a + R := by
    by_contra! h
    rw [min_eq_right h.le] at hit
    linarith
  rw [min_eq_left hy] at hit ⊢
  rw [show min (x + a) (y + b + R) = y + b + R by linarith]
  cases m <;> simp <;> nlinarith [mul_nonneg hk hb]

private theorem stay_budget {x y a b k : ℝ} (hR : 0 < R) (hk : 0 ≤ k)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hy : y ≤ x + R)
    (miss : min (x + a) (y + b + R) - min (y + b) (x + a + R) ≠ R) :
    x + k * y + a ≤ min (x + a) (y + b + R) + k * min (y + b) (x + a + R) := by
  have hx : x + a ≤ y + b + R := by
    by_contra! h
    rw [min_eq_right h.le, min_eq_left (by linarith : y + b ≤ x + a + R)] at miss
    exact miss (by ring)
  have h : y ≤ min (y + b) (x + a + R) := le_min (by linarith) (by linarith)
  rw [min_eq_left hx]
  linarith [mul_le_mul_of_nonneg_left h hk]

/-- Telescoping budget. The coefficient k satisfies (k − 1)R = C.
The constant kR cancels the initial work on the other state. -/
theorem work_potential (hR : 0 < R) {k : ℝ} (hk : 0 ≤ k) (he : k * R = R + C)
    (hf : ∀ n s, 0 ≤ f n s) (m : Bool) (n : ℕ) :
    let p := run R C m f n
    p.paid + k * R ≤ work R f n p.side + k * work R f n (!p.side) := by
  induction n with
  | zero => simp [run, work, distance]
  | succ n ih =>
    let p := run R C m f n
    let s := p.side
    have hx := work_le hR.le f n s
    have hy := work_le hR.le f n (!s)
    rw [Bool.not_not] at hy
    have hd := oriented_work hR.le C m s f n
    have hd' := oriented_work hR.le C m s f (n + 1)
    rw [next_delta, work, work, Bool.not_not] at hd'
    dsimp only [run, advance]
    rw [hd', hd]
    split
    · rename_i hit
      have h := move_budget hR hk he (hf n (!s)) hx hit m
      simp only [work, Bool.not_not]
      dsimp only [s, p] at h
      linarith only [ih, h]
    · rename_i miss
      have h := stay_budget hR hk (hf n s) (hf n (!s)) hy miss
      simp only [work, Bool.not_not]
      dsimp only [s, p] at h
      linarith only [ih, h]

private theorem competitive (hR : 0 < R) {k : ℝ} (hk : 1 ≤ k) (he : k * R = R + C)
    (hf : ∀ n s, 0 ≤ f n s) (m : Bool) (n : ℕ) :
    (run R C m f n).paid ≤ (1 + k) * offline R f n := by
  have hk' : 0 ≤ k := by linarith
  have h := work_potential hR hk' he hf m n
  dsimp only at h
  generalize (run R C m f n).side = s at h
  have hx := work_le hR.le f n s
  have hy := work_le hR.le f n (!s)
  rw [Bool.not_not] at hy
  have ho : offline R f n = min (work R f n s) (work R f n (!s)) := by
    cases s <;> simp [offline, min_comm]
  rw [ho, mul_min_of_nonneg _ _ (by linarith : 0 ≤ 1 + k)]
  apply le_min
  · nlinarith [mul_le_mul_of_nonneg_left hy hk']
  · nlinarith [mul_le_mul_of_nonneg_right hk hR.le]

/-- Both revealed tasks and exact within-window crossings are 3-competitive. -/
theorem wfa_three (hC : 0 < C) (hf : ∀ n s, 0 ≤ f n s) (m : Bool) (n : ℕ) :
    (run C C m f n).paid ≤ 3 * offline C f n := by
  convert competitive hC (k := 2) (by norm_num) (C := C) (by ring) hf m n using 1
  norm_num

private theorem work_mono (h : R ≤ C) (f : ℕ → Bool → ℝ) (n : ℕ) (s : Bool) :
    work R f n s ≤ work C f n s := by
  induction n generalizing s with
  | zero => cases s <;> simp [work, distance, h]
  | succ n ih =>
    rw [work, work]
    exact min_le_min (add_le_add_left (ih s) _)
      (add_le_add (add_le_add_left (ih (!s)) _) h)

/-- Reset credit is R plus the oriented scalar for R = C/2. It pays the full C. -/
theorem reset_four (hC : 0 < C) (hf : ∀ n s, 0 ≤ f n s) (m : Bool) (n : ℕ) :
    (run (C / 2) C m f n).paid ≤ 4 * offline C f n := by
  have hr : C / 2 ≤ C := by linarith
  have h := competitive (half_pos hC) (k := 3) (by norm_num) (C := C) (by ring) hf m n
  have ho : offline (C / 2) f n ≤ offline C f n :=
    min_le_min (work_mono hr f n false) (work_mono hr f n true)
  linarith

private theorem clip_neg (hR : 0 < R) (x : ℝ) : clip R (-x) = -clip R x := by
  have h := clip_identity hR.le 0 x
  have h' := clip_identity hR.le x 0
  rw [zero_sub] at h
  rw [sub_zero] at h'
  rw [← h, ← h']
  ring

/-- Viewed from the incumbent, credit starts at zero, reflects at zero, and resets
on reaching 2R. The signed scalar itself stays at the endpoint on a switch. -/
theorem credit_transition (hR : 0 < R) (C : ℝ) (m : Bool) (p : Account) (c : Bool → ℝ) :
    let q := R + orient p.side p.delta + c p.side - c (!p.side)
    let a := advance R C m p c
    (a.side ≠ p.side ↔ 2 * R ≤ q) ∧
    (a.side ≠ p.side → orient p.side a.delta = R) ∧
    R + orient a.side a.delta = if 2 * R ≤ q then 0 else max 0 q := by
  let d := clip R (p.delta + c false - c true)
  let q := R + orient p.side p.delta + c p.side - c (!p.side)
  have ho : orient p.side d = clip R (q - R) := by
    unfold q d
    cases p.side <;> simp [orient]
    · congr 1
      ring
    · rw [← clip_neg hR]
      congr 1
      ring
  have hf : orient (!p.side) d = -orient p.side d := by
    cases p.side <;> simp [orient]
  dsimp only [advance]
  by_cases h : 2 * R ≤ q
  · rw [clip, min_eq_left (by linarith : R ≤ q - R),
      max_eq_right (by linarith : -R ≤ R)] at ho
    rw [ite_eq_left ho, ite_eq_left h]
    refine ⟨iff_of_true (by simp) h, fun _ => ho, ?_⟩
    change R + orient (!p.side) d = 0
    rw [hf, ho, add_neg_cancel]
  · rw [clip, min_eq_right (by linarith : q - R ≤ R)] at ho
    have hn : orient p.side d ≠ R := by
      rw [ho]
      exact ne_of_lt (max_lt (by linarith) (by linarith))
    rw [ite_eq_right hn, ite_eq_right h]
    refine ⟨iff_of_false (by simp) h, fun he => (he rfl).elim, ?_⟩
    change R + orient p.side d = max 0 q
    rw [ho, ← max_add_add_left]
    simp

private theorem reverse_suffix (C : ℝ) (m : Bool) (f : ℕ → Bool → ℝ) {i n : ℕ}
    (hi : (run C C m f i).delta = C) (hin : i ≤ n) :
    ∃ u ∈ Icc i n, C - (run C C m f n).delta ≤ ∑ j ∈ Ico u n, (f j true - f j false) := by
  induction n, hin using Nat.le_induction with
  | base => exact ⟨i, by simp, by simp [hi]⟩
  | succ n hn ih =>
    obtain ⟨u, hu, h⟩ := ih
    rw [next_delta, clip]
    rcases le_total C ((run C C m f n).delta + f n false - f n true) with ht | ht
    · refine ⟨n + 1, mem_Icc.mpr ⟨by omega, le_rfl⟩, ?_⟩
      rw [min_eq_left ht, Ico_self, sum_empty]
      linarith [le_max_right (-C) C]
    · obtain ⟨hui, hun⟩ := mem_Icc.mp hu
      refine ⟨u, mem_Icc.mpr ⟨hui, by omega⟩, ?_⟩
      rw [min_eq_right ht, sum_Ico_succ_top hun]
      linarith [le_max_right (-C) ((run C C m f n).delta + f n false - f n true)]

/-- A return from +C to −C requires a suffix with net reverse advantage at least 2C.
Further positive saturation can discard part of the earlier forward advantage. -/
theorem hysteresis (C : ℝ) (m : Bool) {i n : ℕ} (hin : i ≤ n)
    (hi : (run C C m f i).delta = C) (hn : (run C C m f n).delta = -C) :
    ∃ u ∈ Icc i n, 2 * C ≤ ∑ j ∈ Ico u n, (f j true - f j false) := by
  obtain ⟨u, hu, h⟩ := reverse_suffix C m f hi hin
  exact ⟨u, hu, by linarith⟩

/-- Two opposing tasks of size d. Only the first two windows are used. -/
def opposing (d : ℝ) (n : ℕ) (s : Bool) : ℝ :=
  if n = 0 then (if s then 0 else d) else (if s then d else 0)

private theorem two_crossings (hR : 0 < R) (C : ℝ) :
    (run R C true (opposing (2 * R)) 2).paid = 4 * R + 2 * C := by
  have hp : clip R (-R + 2 * R - 0) = R := by
    rw [show -R + 2 * R - 0 = R by ring, clip, min_self, max_eq_right (by linarith)]
  have hm : clip R (R + 0 - 2 * R) = -R := by
    rw [show R + 0 - 2 * R = -R by ring, clip, min_eq_right (by linarith), max_self]
  simp only [run, advance, opposing, orient, Bool.false_eq_true, ite_false, ite_true,
    Bool.not_false, Bool.not_true, Nat.one_ne_zero, hp, hm, neg_neg]
  ring

/-- Two exact crossings attain three in divisible time. -/
theorem wfa_sharp (hC : 0 < C) :
    offline C (opposing (2 * C)) 2 = 2 * C ∧
    (run C C true (opposing (2 * C)) 2).paid = 3 * offline C (opposing (2 * C)) 2 := by
  have h : offline C (opposing (2 * C)) 2 = 2 * C := by
    norm_num [offline, work, opposing, distance]
    simp only [min_def]
    split_ifs <;> linarith
  exact ⟨h, by rw [two_crossings hC, h]; ring⟩

/-- Resetting on the smaller alternating trace costs four times the true optimum. -/
theorem reset_sharp (hC : 0 < C) :
    offline C (opposing C) 2 = C ∧
    (run (C / 2) C true (opposing C) 2).paid = 4 * offline C (opposing C) 2 := by
  have h : offline C (opposing C) 2 = C := by
    norm_num [offline, work, opposing, distance]
    simp only [min_def]
    split_ifs <;> linarith
  have ha := two_crossings (half_pos hC) C
  rw [show 2 * (C / 2) = C by ring] at ha
  exact ⟨h, by rw [ha, h]; ring⟩

end Reversible

section Stopping

variable {γ η g C : ℝ} {τ u : ℕ}

/-- Net present gain over never moving, with service first realized at time τ. -/
def moveValue (γ g C : ℝ) (τ : ℕ) : ℝ := γ ^ τ * g / (1 - γ) - C

/-- The tail of the geometric series includes service at τ on survival. -/
theorem geometric_tail (hγ : 0 ≤ γ) (h1 : γ < 1) (g : ℝ) (τ : ℕ) :
    HasSum (fun k : ℕ => γ ^ (τ + k) * g) (γ ^ τ * g / (1 - γ)) := by
  convert (hasSum_geometric_of_lt_one hγ h1).mul_left (γ ^ τ * g) using 1
  · funext n
    rw [pow_add]
    ring
  · rw [div_eq_mul_inv]

/-- For zero lag a fixed horizon agrees on every gain iff it is the mean
residual lifetime, counting the current window. -/
theorem horizon_iff (h1 : γ < 1) (hC : 0 < C) {H : ℝ} (hH : 0 < H) :
    (∀ x ≥ 0, H * x > C ↔ 0 < moveValue γ x C 0) ↔ H = 1 / (1 - γ) := by
  have hd : 0 < 1 - γ := by linarith
  simp only [moveValue, pow_zero, one_mul, sub_pos, lt_div_iff₀ hd]
  constructor
  · intro h
    have hle : H * (C * (1 - γ)) ≤ C :=
      le_of_not_gt (fun h' => lt_irrefl _ ((h _ (by positivity)).mp h'))
    have hge : C / H ≤ C * (1 - γ) := by
      by_contra! h'
      have ht := (h _ (div_nonneg hC.le hH.le)).mpr h'
      rw [mul_div_cancel₀ _ hH.ne'] at ht
      exact (lt_irrefl _ ht)
    rw [eq_div_iff hd.ne']
    have hm := (div_le_iff₀ hH).mp hge
    apply mul_left_cancel₀ hC.ne'
    nlinarith
  · rintro rfl x _
    rw [div_mul_eq_mul_div, one_mul, gt_iff_lt, lt_div_iff₀ hd]

/-- The unique Bellman fixed point compares stopping now with waiting one step
and reconsidering. Zero is available by never exercising. -/
theorem bellman_fixed_point (h1 : γ < 1) (g C v : ℝ) (τ : ℕ) :
    v = max (moveValue γ g C τ) (γ * v) ↔ v = max 0 (moveValue γ g C τ) := by
  generalize moveValue γ g C τ = x
  constructor
  · intro hv
    have h := max_le_iff.mp hv.ge
    have hp : 0 ≤ v := by nlinarith [h.2]
    apply le_antisymm _ (max_le hp h.1)
    rcases le_total (γ * v) x with hx | hx
    · rw [max_eq_left hx] at hv
      exact hv.le.trans (le_max_right _ _)
    · rw [max_eq_right hx] at hv
      have hz : v = 0 := by nlinarith
      exact hz.le.trans (le_max_left _ _)
  · rintro rfl
    rcases le_total 0 x with h | h
    · rw [max_eq_right h, max_eq_left (by nlinarith : γ * x ≤ x)]
    · rw [max_eq_left h, mul_zero, max_eq_right h]

/-- Strict improvement over the option of never moving, including γ = 0. -/
theorem stop_iff (h1 : γ < 1) (g C : ℝ) (τ : ℕ) :
    0 < max 0 (moveValue γ g C τ) ↔ (1 - γ) * C < γ ^ τ * g := by
  rw [lt_max_iff, moveValue, sub_pos, lt_div_iff₀ (sub_pos.mpr h1), mul_comm C]
  simp

/-- Divide by the probability of realizing the first gain to get the exact cutoff. -/
theorem gain_threshold (hγ : 0 < γ) (h1 : γ < 1) (g C : ℝ) (τ : ℕ) :
    0 < max 0 (moveValue γ g C τ) ↔ (1 - γ) * C / γ ^ τ < g := by
  rw [stop_iff h1, div_lt_iff₀ (pow_pos hγ τ), mul_comm g]

/-- Lag multiplies the gross benefit by a survival probability at most one.
A longer delay can only reduce net value. -/
theorem lag_discount (hγ : 0 ≤ γ) (h1 : γ < 1) (hg : 0 ≤ g) (C : ℝ) (hu : τ ≤ u) :
    γ ^ τ ≤ 1 ∧ moveValue γ g C τ + C = γ ^ τ * (moveValue γ g C 0 + C) ∧
      moveValue γ g C u ≤ moveValue γ g C τ := by
  refine ⟨pow_le_one₀ hγ h1.le, ?_, ?_⟩
  · simp [moveValue, mul_div_assoc]
  · unfold moveValue
    have hpow := pow_le_pow_of_le_one hγ h1.le hu
    gcongr

/-- Higher continuation improves both survival to publication and residual duration. -/
theorem continuation_mono (hγ : 0 ≤ γ) (hle : γ ≤ η) (h1 : η < 1)
    (hg : 0 ≤ g) (C : ℝ) (τ : ℕ) :
    moveValue γ g C τ ≤ moveValue η g C τ := by
  have he := hγ.trans hle
  unfold moveValue
  gcongr

end Stopping

section Uncertainty

variable {ι : Type*} {s : Finset ι} {p x : ι → ℝ} {v t σ z : ℝ}

/-- One-sided Cantelli on a finite law. The centered error x may have any shape,
and v can be a conservative upper bound on its second moment. -/
theorem cantelli (hp : ∀ i ∈ s, 0 ≤ p i) (hn : ∑ i ∈ s, p i = 1)
    (hx : ∑ i ∈ s, p i * x i = 0) (hv : 0 ≤ v)
    (hm : ∑ i ∈ s, p i * (x i) ^ 2 ≤ v) (ht : 0 < t) :
    ∑ i ∈ s with t ≤ x i, p i ≤ v / (v + t ^ 2) := by
  let a := v / t
  have ha : 0 ≤ a := div_nonneg hv ht.le
  have he : ∑ i ∈ s, p i * (x i + a) ^ 2 =
      (∑ i ∈ s, p i * (x i) ^ 2) + 2 * a * (∑ i ∈ s, p i * x i) +
        a ^ 2 * ∑ i ∈ s, p i := by
    rw [mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    apply sum_congr rfl
    intro i _
    ring
  rw [hx, hn, mul_zero, add_zero, mul_one] at he
  have h : (∑ i ∈ s with t ≤ x i, p i) * (t + a) ^ 2 ≤ v + a ^ 2 := by
    rw [sum_filter, sum_mul]
    refine le_trans (b := ∑ i ∈ s, p i * (x i + a) ^ 2) ?_ (by linarith)
    apply sum_le_sum
    intro i hi
    split
    · rename_i h
      exact mul_le_mul_of_nonneg_left (by gcongr) (hp i hi)
    · rw [zero_mul]
      exact mul_nonneg (hp i hi) (sq_nonneg _)
  refine ((le_div_iff₀ (by positivity : 0 < (t + a) ^ 2)).mpr h).trans_eq ?_
  rw [div_eq_div_iff (by positivity) (by positivity)]
  unfold a
  field_simp
  ring

/-- A z-standard-error tail has mass at most 1/(1+z²). -/
theorem standardized_tail (hp : ∀ i ∈ s, 0 ≤ p i) (hn : ∑ i ∈ s, p i = 1)
    (hx : ∑ i ∈ s, p i * x i = 0) (hσ : 0 < σ)
    (hm : ∑ i ∈ s, p i * (x i) ^ 2 ≤ σ ^ 2) (hz : 0 < z) :
    ∑ i ∈ s with z * σ ≤ x i, p i ≤ 1 / (1 + z ^ 2) := by
  refine (cantelli hp hn hx (sq_nonneg _) hm (mul_pos hz hσ)).trans_eq ?_
  rw [div_eq_div_iff (by positivity) (by positivity)]
  ring

/-- Clip the lower confidence bound at zero for a nonnegative true saving. -/
def lowerGain (estimate z σ : ℝ) : ℝ := max 0 (estimate - z * σ)

/-- For a truly unprofitable move, the calibrated lower-bound gate has false
positive probability at most δ at one prespecified decision. -/
theorem false_move (hp : ∀ i ∈ s, 0 ≤ p i) (hn : ∑ i ∈ s, p i = 1)
    (hx : ∑ i ∈ s, p i * x i = 0) (hσ : 0 < σ)
    (hm : ∑ i ∈ s, p i * (x i) ^ 2 ≤ σ ^ 2) {δ γ g C : ℝ} {τ : ℕ}
    (hd : 0 < δ) (hd1 : δ < 1) (hγ : 0 ≤ γ) (h1 : γ < 1) (hg : 0 ≤ g)
    (bad : moveValue γ g C τ ≤ 0) :
    let z := Real.sqrt ((1 - δ) / δ)
    ∑ i ∈ s with 0 < moveValue γ (lowerGain (g + x i) z σ) C τ, p i ≤ δ := by
  let z := Real.sqrt ((1 - δ) / δ)
  have hu := div_pos (sub_pos.mpr hd1) hd
  have hz : 0 < z := Real.sqrt_pos_of_pos hu
  have he : 1 / (1 + z ^ 2) = δ := by
    rw [div_eq_iff (by positivity), show z ^ 2 = (1 - δ) / δ from Real.sq_sqrt hu.le]
    field_simp
    ring
  refine le_trans ?_ ((standardized_tail hp hn hx hσ hm hz).trans_eq he)
  apply sum_le_sum_of_subset_of_nonneg
  · intro i hi
    obtain ⟨his, hmove⟩ := mem_filter.mp hi
    refine mem_filter.mpr ⟨his, ?_⟩
    by_contra! h
    have hl : lowerGain (g + x i) z σ ≤ g := max_le hg (by linarith)
    have hle : moveValue γ (lowerGain (g + x i) z σ) C τ ≤ moveValue γ g C τ := by
      unfold moveValue
      gcongr
    exact (hle.trans bad).not_gt hmove
  · intro i hi _
    exact hp i (mem_filter.mp hi).1

end Uncertainty

end

end MLResearch.RebalancerOnlineSkiRentalAndBellmanStopping
