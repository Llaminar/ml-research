/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.GQACertifiedSecantMultipole
import MLResearch.GQANearLinearBarriersAndLattice

/-!
# Certified hybrid full-prefix GQA at Llaminar `b175b9e5`

The four-tier `H-GQA` certificate treats sinks and the local window exactly (tier 0),
adds the union of sibling heavy hitters (tier 1), and estimates the remaining tail
with polynomial moments or secant blocks (tier 2). The output gate (tier 3) uses a
coordinate error bound or a rounding-cell enclosure and falls back to the dense row.
The residual identity cancels the exact contributions, so a relative tail-weight
error is damped by the fraction of true mass in the tail.

Llaminar's QFN 12:1 GQA/QSA geometry has 24 query heads and two KV owners, with
256 key and value coordinates per head. Siblings share the moment build and retain
individual readouts. Including the denominator, each FP32 feature costs 1,028 bytes
per owner. The MI50 and 7900 XTX 64 KiB LDS budgets fit 63 features each, and the
specified RTX 3090 48 KiB SMEM budget fits 47, before scratch allocation.

OpenAI Result 139 concerns sampling continuous strongly log-concave potentials.
The three logits in `midpoint_nonconcave` exhibit a failure of discrete log-concavity.
OpenAI Result 234 assumes Haar eigenvectors in a spin-glass pressure limit.
Applying that result to a deterministic attention row would require additional hypotheses.
-/

namespace MLResearch.GQAHybridNearLinearAndLlaminar

open Finset

variable {ι : Type*}

/-- Removing the exact tokens leaves a disjoint tail. -/
theorem cut_disjoint [DecidableEq ι] (U E : Finset ι) :
    Disjoint E (U \ E) := disjoint_sdiff

/-- The tail, additional heavy hitters, and initial exact set partition a visible sum. -/
theorem three_sums [DecidableEq ι] (U E H : Finset ι)
    (e : E ⊆ U) (h : H ⊆ U \ E) (f : ι → ℝ) :
    (∑ j ∈ (U \ E) \ H, f j) + (∑ j ∈ H, f j) + (∑ j ∈ E, f j) = ∑ j ∈ U, f j := by
  rw [sum_sdiff h, sum_sdiff e]

/-- The shared heavy set contains every token nominated by any of the twelve siblings. -/
theorem union_catches [DecidableEq ι] (S : Fin 12 → Finset ι)
    (h : Fin 12) {j : ι} (hj : j ∈ S h) :
    j ∈ univ.biUnion S := mem_biUnion.mpr ⟨h, mem_univ _, hj⟩

/-- Coordinate half-widths and a residual bound enclose a projected logit deviation. -/
theorem projected_box {k : ℕ} (q x b : Fin k → ℝ) {t r : ℝ}
    (hx : ∀ a, |x a| ≤ b a) (ht : |t| ≤ r) :
    |(∑ a, q a * x a) + t| ≤ (∑ a, |q a| * b a) + r := by
  refine (abs_add_le ..).trans (add_le_add ?_ ht)
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun a _ => ?_)
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (hx a) (abs_nonneg _)

/-- A two-sided band limits the difference between any two surviving tail logits. -/
theorem tail_width (T : Finset ι) (s : ι → ℝ) {l u : ℝ}
    (h : ∀ j ∈ T, l ≤ s j ∧ s j ≤ u) {i j : ι}
    (hi : i ∈ T) (hj : j ∈ T) : |s i - s j| ≤ u - l := by
  obtain ⟨a, b⟩ := h i hi
  obtain ⟨c, d⟩ := h j hj
  exact abs_le.mpr ⟨by linarith, by linarith⟩

/-- Contracting the shared feature sums gives the weighted readout for one head. -/
theorem state_contract {R : ℕ} (U : Finset ι) (a : Fin R → ℝ)
    (b : Fin R → ι → ℝ) (v : ι → ℝ) :
    (∑ t, a t * ∑ j ∈ U, b t j * v j) = ∑ j ∈ U, (∑ t, a t * b t j) * v j := by
  simp only [mul_sum, sum_mul, mul_assoc]
  exact sum_comm

/-- Correcting each exact token once leaves approximate weights only on the tail. -/
theorem replace_once [DecidableEq ι] (U E : Finset ι) (h : E ⊆ U)
    (w p : ι → ℝ) :
    (∑ j ∈ U, p j) + (∑ j ∈ E, (w j - p j)) = (∑ j ∈ U \ E, p j) + ∑ j ∈ E, w j := by
  have hh := sum_sdiff (f := p) h
  rw [sum_sub_distrib]
  linarith

/-- Compose the polynomial and projection errors relative to the true weight. -/
theorem projected_relative {w x P b c : ℝ}
    (hp : |P - x| ≤ b * x) (hx : |x - w| ≤ c * w) (hb : 0 ≤ b) :
    |P - w| ≤ (b * (1 + c) + c) * w := by
  have h := (abs_le.mp hx).2
  have he : x ≤ (1 + c) * w := by linarith
  calc
    |P - w| = |(P - x) + (x - w)| := by ring_nf
    _ ≤ |P - x| + |x - w| := abs_add_le ..
    _ ≤ b * x + c * w := add_le_add hp hx
    _ ≤ _ := by nlinarith [mul_le_mul_of_nonneg_left he hb]

/-- The quotient error equals the centered residual divided by the true mass. -/
theorem residual_identity {A Z a z y : ℝ} (hz : Z ≠ 0) (hy : a = y * z) :
    A / Z - y = ((A - a) - y * (Z - z)) / Z := by
  rw [hy]
  field_simp
  ring

/-- A residual enclosure and a positive mass floor certify the output coordinate. -/
theorem master_eta {A Z a z y L B : ℝ} (hl : 0 < L) (hz : L ≤ Z)
    (hy : a = y * z) (he : |(A - a) - y * (Z - z)| ≤ B) : |A / Z - y| ≤ B / L := by
  have hp := hl.trans_le hz
  rw [residual_identity hp.ne' hy, abs_div, abs_of_pos hp]
  exact (div_le_div_of_nonneg_right he hp.le).trans
    (div_le_div_of_nonneg_left ((abs_nonneg _).trans he) hl hz)

/-- Relative weight error and a value radius bound the centered residual by tail mass. -/
theorem tail_budget (T : Finset ι) (w p v : ι → ℝ) {y b D : ℝ}
    (he : ∀ j ∈ T, |w j - p j| ≤ b * w j)
    (hv : ∀ j ∈ T, |v j - y| ≤ D) :
    |∑ j ∈ T, (w j - p j) * (v j - y)| ≤ b * D * (∑ j ∈ T, w j) := by
  rw [mul_sum]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j hj => ?_)
  rw [abs_mul]
  have h := mul_le_mul (he j hj) (hv j hj) (abs_nonneg _)
    ((abs_nonneg _).trans (he j hj))
  nlinarith

/-- The tail fraction is bounded by the mass fraction outside tier 0. -/
theorem sink_damping {Z Z₀ Z₁ T K : ℝ} (hZ : 0 < Z) (h1 : 0 ≤ Z₁)
    (hk : 0 ≤ K) (h : Z = Z₀ + Z₁ + T) : (T / Z) * K ≤ (1 - Z₀ / Z) * K := by
  apply mul_le_mul_of_nonneg_right _ hk
  apply (div_le_iff₀ hZ).mpr
  rw [sub_mul, one_mul, div_mul_cancel₀ _ hZ.ne']
  linarith

/-- An upper bound on total mass gives a lower bound on the normalized sink mass. -/
theorem sink_floor {m Z U : ℝ} (hm : 0 ≤ m) (hz : 0 < Z) (hu : Z ≤ U) :
    m / U ≤ m / Z := div_le_div_of_nonneg_left hm hz hu

/-- A common component of weight `a` scales rowwise ℓ¹ distance by `1 - a`. -/
theorem common_component (U : Finset ι) (s x y : ι → ℝ) {a : ℝ}
    (ha : a ≤ 1) :
    (∑ j ∈ U, |(a * s j + (1 - a) * x j) - (a * s j + (1 - a) * y j)|) =
      (1 - a) * ∑ j ∈ U, |x j - y j| := by
  rw [mul_sum]
  refine sum_congr rfl fun j _ => ?_
  rw [show a * s j + (1 - a) * x j - (a * s j + (1 - a) * y j) = (1 - a) * (x j - y j) by ring,
      abs_mul, abs_of_nonneg (sub_nonneg.mpr ha)]

/-- An error enclosure strictly inside one rounding cell certifies the emitted word. -/
theorem cell_word {α : Type*} (Q : ℝ → α) {x y e l u : ℝ}
    (h : |x - y| ≤ e) (hl : l < y - e) (hu : y + e < u)
    (hc : ∀ t, l < t → t < u → Q t = Q y) : Q x = Q y := by
  obtain ⟨h₁, h₂⟩ := abs_le.mp h
  exact hc x (by linarith) (by linarith)

/-- Returning the dense coordinate when the bound exceeds tolerance meets the tolerance. -/
theorem fallback_safe {x y e tol : ℝ} (he : |x - y| ≤ e) (ht : 0 ≤ tol) :
    |x - (if e ≤ tol then y else x)| ≤ tol := by
  split_ifs with h
  · exact he.trans h
  · simpa using ht

/-- Changing only the mass of a zero-valued tail can move the full output by one quarter. -/
theorem mass_counterexample :
    |((1 : ℝ) / (1 + 1)) - 1 / (1 + 3)| = 1 / 4 := by norm_num

/-- On a uniform row, renormalizing any 64 selected tokens can incur error 63/32. -/
theorem diffuse_gap (S : Finset (Fin 4096)) (hs : S.card = 64) :
    let p := fun _ : Fin 4096 => (1 / 4096 : ℝ)
    let v := fun j => if j ∈ S then (1 : ℝ) else -1
    |((∑ j ∈ S, p j * v j) / (∑ j ∈ S, p j)) - (∑ j, p j * v j)| = 63 / 32 := by
  exact (GQANearLinearBarriersAndLattice.diffuse_top64_failure S hs).2.2.2.2.1

/-- A single exact needle corrects a flat tail mean in proportion to its mass fraction. -/
theorem needle_plus_flat {m s : ℝ} (hs : 0 < s) (hm : 0 ≤ m) (a b : ℝ) :
    (s * a + m * b) / (s + m) = b + s * (a - b) / (s + m) := by
  have h : s + m ≠ 0 := by positivity
  field_simp
  ring

/-- QSA keeps up to 512 complete four-token pools and the visible incomplete pool. -/
def selected (v : ℕ) : ℕ := 4 * min (v / 4) 512 + v % 4

/-- The selector retains the entire row through visibility 2,051. -/
theorem selected_identity {v : ℕ} (h : v ≤ 2051) : selected v = v := by
  unfold selected
  rw [min_eq_left (by omega)]
  omega

/-- At visibility 2,052 the selected count drops to 2,048. -/
theorem selected_cliff :
    selected 2051 = 2051 ∧ selected 2052 = 2048 ∧ selected 262144 = 2048 := by
  decide

/-- Sharing the build across twelve readouts saves eleven copies of the build cost. -/
theorem shared_build (b q : ℕ) : 12 * (b + q) = (b + 12 * q) + 11 * b := by omega

/-- Number of monomials of total degree at most `p` in `r` coordinates. -/
def features (r p : ℕ) : ℕ := Nat.choose (r + p) p

/-- One packed FP32 moment state fits exactly when the byte budget covers its features. -/
theorem state_fits (r p C : ℕ) :
    1028 * features r p ≤ C ↔ features r p ≤ C / 1028 := by
  rw [Nat.le_div_iff_mul_le (by decide : 0 < 1028), Nat.mul_comm]

/-- Feature capacities at 64 and 48 KiB, with three concrete rank and degree choices. -/
theorem local_limits :
    65536 / 1028 = 63 ∧ 49152 / 1028 = 47 ∧
    features 5 3 = 56 ∧ features 8 2 = 45 ∧ features 9 2 = 55 := by decide

/-- A capped probe followed by a dense replay costs at most the replay plus the cap. -/
theorem cap_fallback (probe cap dense : ℕ) (h : probe ≤ cap) :
    probe + dense ≤ dense + cap := by omega

/-- An exact set below half the row size misses a member of any half-row heavy set. -/
theorem half_heavy (H E : Finset ι) {n : ℕ}
    (h : H.card = n / 2) (c : E.card < n / 2) : ¬ H ⊆ E := by
  intro hs
  have := card_le_card hs
  omega

/-- A secant block contributes a mass-error term and a centered-value error term. -/
theorem secant_residual {A c Z z y e f : ℝ}
    (hm : |Z - z| ≤ e) (hv : |A - c * Z| ≤ f) :
    |(A - c * z) - y * (Z - z)| ≤ |c - y| * e + f := by
  calc
    |(A - c * z) - y * (Z - z)| = |(c - y) * (Z - z) + (A - c * Z)| := by ring_nf
    _ ≤ |(c - y) * (Z - z)| + |A - c * Z| := abs_add_le ..
    _ ≤ _ := by
      rw [abs_mul]
      exact add_le_add (mul_le_mul_of_nonneg_left hm (abs_nonneg _)) hv

/-- The logit triple `(L, 0, L)` with positive endpoints violates midpoint concavity. -/
theorem midpoint_nonconcave {L : ℝ} (h : 0 < L) :
    ¬ (L + L ≤ 2 * (0 : ℝ)) := by linarith

end MLResearch.GQAHybridNearLinearAndLlaminar
