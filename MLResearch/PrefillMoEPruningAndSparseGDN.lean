/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import Mathlib.Data.Nat.Choose.Bounds
import Mathlib.Algebra.Order.Floor.Div
import MLResearch.HyperConnectionAndTerminalPrefill
import MLResearch.GDNFusedWYAndParallelScan
import MLResearch.GDNTreeWYAndBlockInverse
import MLResearch.MoEPrefetchAndExactSuperaccumulators
import MLResearch.SparseSwiGLUAndMoEGauge

/-!
# Adaptive prefill, terminal graph slices and streaming WY

Expert error is measured in Euclidean output space. Ordered programs can instead
operate on arbitrary words. Work, storage and calibrated time have separate ledgers.
The numerical fixtures use the 512-row and 83-row dispatches of a 595-token prompt.
-/

namespace MLResearch.PrefillMoEPruningAndSparseGDN

open Finset
open scoped NNReal RealInnerProductSpace Matrix.Norms.L2Operator

/-- Real expert output with the Euclidean norm. -/
abbrev Output (d : ℕ) := EuclideanSpace ℝ (Fin d)

section Pruning

variable {k d : ℕ}

/-- The router has already sorted its selected slots, including its tie break. -/
def headRanks (k r : ℕ) := univ.filter (fun i : Fin k => i.val < r)

/-- Weighted sum on any set of selected slots. -/
noncomputable def mixture (S : Finset (Fin k)) (w : Fin k → ℝ) (e : Fin k → Output d) :=
  ∑ i ∈ S, w i • e i

/-- Weighted sum of certified scalar radii. -/
noncomputable def envelope (S : Finset (Fin k)) (w b : Fin k → ℝ) :=
  ∑ i ∈ S, w i * b i

/-- Maximum on a finite set of norms, with value zero on the empty set. -/
noncomputable def peak (S : Finset (Fin k)) (e : Fin k → Output d) : ℝ :=
  (S.sup (fun i => ‖e i‖₊) : ℝ≥0)

private theorem mixture_partition (H : Finset (Fin k)) (w : Fin k → ℝ) (e : Fin k → Output d) :
    mixture H w e + mixture Hᶜ w e = mixture univ w e := sum_add_sum_compl ..

private theorem norm_chain (S : Finset (Fin k)) (w : Fin k → ℝ) (hw : ∀ i, 0 ≤ w i)
    (e : Fin k → Output d) :
    ‖mixture S w e‖ ≤ envelope S w (fun i => ‖e i‖) ∧
      envelope S w (fun i => ‖e i‖) ≤ (∑ i ∈ S, w i) * peak S e := by
  constructor
  · simpa [mixture, envelope, norm_smul, Real.norm_eq_abs, abs_of_nonneg (hw _)] using
      norm_sum_le S (fun i => w i • e i)
  · unfold envelope
    rw [sum_mul]
    exact sum_le_sum fun i hi => mul_le_mul_of_nonneg_left
      (show ‖e i‖ ≤ peak S e from NNReal.coe_le_coe.mpr (le_sup (f := fun j => ‖e j‖₊) hi)) (hw i)

/-- Dropping the complement leaves precisely its vector contribution. -/
theorem drop_tail_norm_chain (H : Finset (Fin k)) (w : Fin k → ℝ) (hw : ∀ i, 0 ≤ w i)
    (e : Fin k → Output d) :
    let err := mixture univ w e - mixture H w e
    err = mixture Hᶜ w e ∧ ‖err‖ ≤ envelope Hᶜ w (fun i => ‖e i‖) ∧
      envelope Hᶜ w (fun i => ‖e i‖) ≤ (∑ i ∈ Hᶜ, w i) * peak Hᶜ e := by
  dsimp only
  rw [← mixture_partition H, add_sub_cancel_left]
  exact ⟨rfl, norm_chain _ _ hw _⟩

private theorem aligned_norm (S : Finset (Fin k)) (w b : Fin k → ℝ)
    (hw : ∀ i, 0 ≤ w i) (hb : ∀ i ∈ S, 0 ≤ b i) (u : Output d) (hu : ‖u‖ = 1) :
    ‖mixture S w (fun i => b i • u)‖ = envelope S w b := by
  have hp : 0 ≤ envelope S w b := sum_nonneg fun i hi => mul_nonneg (hw i) (hb i hi)
  unfold envelope at hp ⊢
  simp only [mixture, smul_smul, ← sum_smul, norm_smul, Real.norm_eq_abs,
    abs_of_nonneg hp, hu, mul_one]

/-- Collinear tails attain the individual-radius certificate. Constant radii attain the
mass-times-maximum certificate too, including when the tail is empty. -/
theorem drop_tail_bound_attained (S : Finset (Fin k)) (w b : Fin k → ℝ)
    (hw : ∀ i, 0 ≤ w i) (hb : ∀ i ∈ S, 0 ≤ b i) (u : Output d) (hu : ‖u‖ = 1) :
    let e := fun i => b i • u
    ‖mixture S w e‖ = envelope S w b ∧
    (‖mixture S w e‖ = (∑ i ∈ S, w i) * peak S e ↔
      ∀ i ∈ S, 0 < w i → b i = peak S e) ∧
    ∀ B, (∀ i ∈ S, b i = B) →
      ‖mixture S w e‖ = (∑ i ∈ S, w i) * B ∧
      ‖mixture S w e‖ = (∑ i ∈ S, w i) * peak S e := by
  intro e
  have h := aligned_norm S w b hw hb u hu
  have bound (i) (hi : i ∈ S) : b i ≤ peak S e := by
    have ht : ‖e i‖ ≤ peak S e := NNReal.coe_le_coe.mpr (le_sup (f := fun j => ‖e j‖₊) hi)
    simpa [e, norm_smul, abs_of_nonneg (hb i hi), hu] using ht
  refine ⟨h, ?_, fun B hB => ?_⟩
  · change ‖mixture S w (fun i => b i • u)‖ = _ ↔ _
    rw [h, envelope, sum_mul, sum_eq_sum_iff_of_le
      (fun i hi => mul_le_mul_of_nonneg_left (bound i hi) (hw i))]
    constructor
    · exact fun he i hi hp => mul_left_cancel₀ hp.ne' (he i hi)
    · intro he i hi
      rcases (hw i).eq_or_lt with hz | hp
      · rw [← hz, zero_mul, zero_mul]
      · rw [he i hi hp]

  have he : envelope S w b = (∑ i ∈ S, w i) * B := by
    rw [sum_mul]
    exact sum_congr rfl fun i hi => by rw [hB i hi]
  refine ⟨h.trans he, ?_⟩
  by_cases hs : S.Nonempty
  · obtain ⟨j, hj⟩ := hs
    have hnorm (i) (hi : i ∈ S) : ‖b i • u‖ = B := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hb i hi), hu, mul_one, hB i hi]
    have hm : S.sup (fun i => ‖b i • u‖₊) = ‖b j • u‖₊ := by
      apply le_antisymm _ (le_sup hj)
      exact Finset.sup_le fun i hi =>
        (show ‖b i • u‖ ≤ ‖b j • u‖ from ((hnorm i hi).trans (hnorm j hj).symm).le)
    simpa only [e, peak, hm, coe_nnnorm, hnorm j hj] using h.trans he
  · simp_all [e]

/-- Kept output divided by the actual kept mass. -/
noncomputable def renorm (H : Finset (Fin k)) (w : Fin k → ℝ) (e : Fin k → Output d) :=
  (∑ i ∈ H, w i)⁻¹ • mixture H w e

private theorem centered (H : Finset (Fin k)) (w : Fin k → ℝ) (e : Fin k → Output d)
    (hW : (∑ i ∈ H, w i) ≠ 0) :
    mixture univ w e - renorm H w e =
      mixture Hᶜ w (fun i => e i - renorm H w e) +
        ((∑ i, w i) - 1) • renorm H w e := by
  have hh : (∑ i ∈ H, w i) • renorm H w e = mixture H w e := by
    simp [renorm, smul_smul, hW]
  rw [← mixture_partition H, ← hh, ← sum_add_sum_compl H w]
  simp only [mixture, smul_sub, sum_sub_distrib, ← sum_smul, sub_smul, add_smul, one_smul]
  abel

/-- Centering on the renormalized head gives both sharp tail bounds. -/
theorem renorm_centered_identity_bound (H : Finset (Fin k)) (w : Fin k → ℝ)
    (e : Fin k → Output d) (hw : ∀ i, 0 ≤ w i)
    (hW : (∑ i ∈ H, w i) ≠ 0) :
    let z := renorm H w e
    let v := fun i => e i - z
    let err := mixture univ w e - z
    err = mixture Hᶜ w v + ((∑ i, w i) - 1) • z ∧
    (∑ i, w i = 1 → err = mixture Hᶜ w v ∧ ‖err‖ ≤ envelope Hᶜ w (fun i => ‖v i‖) ∧
      envelope Hᶜ w (fun i => ‖v i‖) ≤ (∑ i ∈ Hᶜ, w i) * peak Hᶜ v ∧
      ∀ (D : ℝ) (u : Output d), 0 ≤ D → ‖u‖ = 1 →
        (∀ i ∈ Hᶜ, e i = z + D • u) → ‖err‖ = (∑ i ∈ Hᶜ, w i) * D) := by
  dsimp only
  have hid := centered H w e hW
  refine ⟨hid, fun hs => ?_⟩
  rw [hs, sub_self, zero_smul, add_zero] at hid
  rw [hid]
  obtain ⟨ha, hb⟩ := norm_chain Hᶜ w hw (fun i => e i - renorm H w e)
  refine ⟨rfl, ha, hb, fun D u hD hu he => ?_⟩
  have hh : mixture Hᶜ w (fun i => e i - renorm H w e) =
      mixture Hᶜ w (fun _ => D • u) := by
    exact sum_congr rfl fun i hi => by simp only [he i hi, add_sub_cancel_left]
  rw [hh, aligned_norm _ _ _ hw (fun _ _ => hD) u hu, envelope, sum_mul]

private theorem halfspace (x z : Output d) :
    ‖x - z‖ < ‖x‖ ↔ ‖z‖ ^ 2 < 2 * ⟪x, z⟫ := by
  rw [← sq_lt_sq₀ (norm_nonneg _) (norm_nonneg _), norm_sub_sq_real]
  constructor <;> intro h <;> linarith

/-- The actual-error comparison tests a single half-space at the weighted tail mean.
Strict pointwise spread certificates imply that test even if tail vectors cancel. -/
theorem renorm_strict_improvement_iff (H : Finset (Fin k)) (w : Fin k → ℝ)
    (e : Fin k → Output d) (hw : ∀ i, 0 < w i) (hs : ∑ i, w i = 1)
    (hW : (∑ i ∈ H, w i) ≠ 0) (hq : 0 < ∑ i ∈ Hᶜ, w i) :
    let q := ∑ i ∈ Hᶜ, w i
    let μ := q⁻¹ • mixture Hᶜ w e
    let z := renorm H w e
    let y := mixture univ w e
    ‖y - z‖ = q * ‖μ - z‖ ∧ ‖y - mixture H w e‖ = q * ‖μ‖ ∧
      (‖y - z‖ < ‖y - mixture H w e‖ ↔ ‖z‖ ^ 2 < 2 * ⟪μ, z⟫) ∧
      (∀ D : ℝ, (∀ i ∈ Hᶜ, ‖e i - z‖ ≤ D ∧ D < ‖e i‖) →
        ‖y - z‖ < ‖y - mixture H w e‖) := by
  intro q μ z y
  have ht : q • μ = mixture Hᶜ w e := by simp [μ, smul_smul, hq.ne', q]
  have hd := (drop_tail_norm_chain H w (fun i => (hw i).le) e).1
  have hc := ((renorm_centered_identity_bound H w e (fun i => (hw i).le) hW).2 hs).1
  change y - z = ∑ i ∈ Hᶜ, w i • (e i - z) at hc
  simp only [smul_sub, sum_sub_distrib, ← sum_smul] at hc
  change y - z = mixture Hᶜ w e - q • z at hc
  rw [← ht, ← smul_sub] at hc
  change y - mixture H w e = mixture Hᶜ w e at hd
  rw [← ht] at hd
  rw [hc, hd, norm_smul, norm_smul, Real.norm_eq_abs, abs_of_pos hq, mul_lt_mul_iff_right₀ hq]
  refine ⟨rfl, rfl, halfspace μ z, fun D hD => (halfspace μ z).mpr ?_⟩
  have hn : Hᶜ.Nonempty := by
    by_contra! h
    simp [h] at hq
  have hh := sum_lt_sum_of_nonempty hn (fun i hi =>
    mul_lt_mul_of_pos_left ((halfspace _ _).mp ((hD i hi).1.trans_lt (hD i hi).2)) (hw i))
  rw [← sum_mul] at hh
  have hi : ⟪mixture Hᶜ w e, z⟫ = ∑ i ∈ Hᶜ, w i * ⟪e i, z⟫ := by
    simp [mixture, sum_inner, real_inner_smul_left]
  rw [← ht, real_inner_smul_left] at hi
  have eq : (∑ i ∈ Hᶜ, w i * (2 * ⟪e i, z⟫)) = 2 * (q * ⟪μ, z⟫) := by
    rw [hi, mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  rw [eq] at hh
  exact (mul_lt_mul_iff_right₀ hq).mp (by linarith)

/-- The prelaunch real SwiGLU envelope includes the squared input radius. -/
theorem swiglu_expert_output_envelope {h f : ℕ} (G U : Matrix (Fin f) (Fin h) ℝ)
    (D : Matrix (Fin d) (Fin f) ℝ) (x : Output h) :
    ‖SparseSwiGLUAndMoEGauge.expertOutput G U D x‖ ≤ ‖D‖ * ‖G‖ * ‖U‖ * ‖x‖ ^ 2 :=
  SparseSwiGLUAndMoEGauge.whole_expert_operator_le G U D x


/-- Certificate from total weighted radius, kept mass and kept weighted radius. -/
noncomputable def gatePrice (normalize : Bool) (total W kept : ℝ) :=
  total - kept + if normalize then (1 - W) / W * kept else 0

/-- The scalar scan tests the current rank, updating just two running sums on failure.
Fuel counts the remaining ranks. The last rank is the full-policy fallback. -/
noncomputable def prefixScan (normalize : Bool) (w b : Fin k → ℝ) (total ε : ℝ) :
    ℕ → ℕ → ℝ → ℝ → ℕ
  | 0, r, _, _ => r
  | n + 1, r, W, kept =>
    if gatePrice normalize total W kept ≤ ε then r else
      if h : r < k then prefixScan normalize w b total ε n (r + 1)
        (W + w ⟨r, h⟩) (kept + w ⟨r, h⟩ * b ⟨r, h⟩) else r

private theorem rank_succ {r : ℕ} (hr : r < k) (f : Fin k → ℝ) :
    ∑ i ∈ headRanks k (r + 1), f i = (∑ i ∈ headRanks k r, f i) + f ⟨r, hr⟩ := by
  have he : headRanks k (r + 1) = insert ⟨r, hr⟩ (headRanks k r) := by
    ext i
    simp [headRanks, Fin.ext_iff]
    omega
  rw [he, sum_insert (by simp [headRanks]), add_comm]

private theorem full_ranks : headRanks k k = univ := by ext i; simp [headRanks]

/-- The prelaunch price for a positive prefix. -/
noncomputable def prefixPrice (normalize : Bool) (w b : Fin k → ℝ) (r : ℕ) :=
  gatePrice normalize (envelope univ w b) (∑ i ∈ headRanks k r, w i)
    (envelope (headRanks k r) w b)

private theorem scan_spec (normalize : Bool) (w b : Fin k → ℝ) (ε : ℝ)
    (last : prefixPrice normalize w b k ≤ ε) (n r : ℕ) (h : r + n = k) :
    let s := prefixScan normalize w b (envelope univ w b) ε n r (∑ i ∈ headRanks k r, w i)
      (envelope (headRanks k r) w b)
    r ≤ s ∧ s ≤ k ∧ prefixPrice normalize w b s ≤ ε ∧
      ∀ j, r ≤ j → j < s → ε < prefixPrice normalize w b j := by
  induction n generalizing r with
  | zero => simp_all [prefixScan]
  | succ n ih =>
    have hr : r < k := by omega
    dsimp only
    rw [prefixScan]
    split
    · exact ⟨le_rfl, hr.le, by assumption, fun j hj hj' => by omega⟩
    · rename_i fail
      rw [← rank_succ hr w]
      have he := rank_succ hr (fun i => w i * b i)
      change envelope (headRanks k (r+1)) w b = envelope (headRanks k r) w b + _ at he
      rw [← he]
      obtain ⟨hl, hu, pass, minimal⟩ := ih (r+1) (by omega)
      refine ⟨by omega, hu, pass, fun j hj hj' => ?_⟩
      rcases eq_or_lt_of_le hj with rfl | hj
      · exact lt_of_not_ge fail
      · exact minimal j hj hj'

/-- The first successful prefix is minimal and its actual vector error meets budget.
The full prefix always passes. Each of the at most k tests uses only router scalars. -/
theorem first_certified_prefix_spec (normalize : Bool) (w b : Fin k → ℝ) (e : Fin k → Output d)
    (hk : 0 < k) (hw : ∀ i, 0 < w i) (hs : ∑ i, w i = 1) (hb : ∀ i, ‖e i‖ ≤ b i)
    (ε : ℝ) (hε : 0 ≤ ε) :
    let r := prefixScan normalize w b (envelope univ w b) ε (k-1) 1
      (∑ i ∈ headRanks k 1, w i) (envelope (headRanks k 1) w b)
    let H := headRanks k r
    1 ≤ r ∧ r ≤ k ∧ prefixPrice normalize w b k = 0 ∧ prefixPrice normalize w b r ≤ ε ∧
      (∀ j, 1 ≤ j → j < r → ε < prefixPrice normalize w b j) ∧
      ‖mixture univ w e - (if normalize then renorm H w e else mixture H w e)‖ ≤ ε := by
  intro r H
  have last : prefixPrice normalize w b k = 0 := by
    cases normalize <;> simp [prefixPrice, gatePrice, full_ranks, hs]
  obtain ⟨hl, hu, pass, minimal⟩ := scan_spec normalize w b ε (last ▸ hε) (k-1) 1 (by omega)
  change 1 ≤ r at hl
  refine ⟨hl, hu, last, pass, minimal, le_trans ?_ pass⟩
  let W := ∑ i ∈ H, w i
  have pos : 0 < W := sum_pos (fun i _ => hw i) ⟨⟨0,hk⟩, by simp [H, headRanks]; omega⟩
  have mass := sum_add_sum_compl H w
  change W + (∑ i ∈ Hᶜ, w i) = _ at mass
  rw [hs] at mass
  have rem : (∑ i ∈ Hᶜ, w i) = 1 - W := by linarith
  have rad : envelope univ w b - envelope H w b = envelope Hᶜ w b := by
    have := sum_add_sum_compl H (fun i => w i * b i)
    unfold envelope
    linarith
  have bound (S : Finset (Fin k)) : ‖mixture S w e‖ ≤ envelope S w b :=
    (norm_chain S w (fun i => (hw i).le) e).1.trans
      (sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hb i) (hw i).le)
  change _ ≤ gatePrice normalize (envelope univ w b) W (envelope H w b)
  cases normalize with
  | false =>
    simp only [Bool.false_eq_true, ite_false, gatePrice, rad, add_zero]
    rw [(drop_tail_norm_chain H w (fun i => (hw i).le) e).1]
    exact bound _
  | true =>
    simp only [ite_true, gatePrice, rad]
    rw [((renorm_centered_identity_bound H w e (fun i => (hw i).le) pos.ne').2 hs).1]
    simp only [mixture, smul_sub, sum_sub_distrib, ← sum_smul]
    refine (norm_sub_le ..).trans (add_le_add (bound Hᶜ) ?_)
    have hq : 0 ≤ 1-W := rem ▸ sum_nonneg (fun i (_ : i ∈ Hᶜ) => (hw i).le)
    rw [norm_smul, rem, Real.norm_eq_abs, abs_of_nonneg hq]
    change (1-W) * ‖W⁻¹ • mixture H w e‖ ≤ _
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr pos), div_eq_mul_inv, mul_assoc]
    exact mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_left (bound H) (inv_nonneg.mpr pos.le)) (rem ▸ sum_nonneg
        (fun i (_ : i ∈ Hᶜ) => (hw i).le))

end Pruning

/-- Prefix pruning partitions route incidences. A distinct expert disappears precisely
when its final surviving slot disappears. TP costs count six dense FLOPs per H by F slice. -/
theorem route_and_shard_work_after_prefix_drop {M E : ℕ} (k H F : ℕ) (r : Fin M → ℕ)
    (hr : ∀ t, r t ≤ k) (expert : (Σ _ : Fin M, ℕ) → Fin E)
    (cost : (Σ _ : Fin M, ℕ) → ℚ) (hc : ∀ x, 0 ≤ cost x) :
    let allSlots := univ.sigma (fun _ : Fin M => range k)
    let keep := univ.sigma (fun t : Fin M => range (r t))
    let drop := allSlots \ keep
    let D := ∑ t, (k - r t)
    keep.card = M*k-D ∧ drop.card = D ∧
      (∑ x ∈ allSlots, cost x) - (∑ x ∈ keep, cost x) = ∑ x ∈ drop, cost x ∧
      (0 < ∑ x ∈ drop, cost x ↔ ∃ x ∈ drop, 0 < cost x) ∧
      (∑ _ ∈ drop, 6*H*F) = 6*H*F*D ∧
      ((keep.image expert).card < (allSlots.image expert).card ↔
        ∃ e ∈ allSlots.image expert, e ∉ keep.image expert) := by
  intro allSlots keep drop D
  have sub : keep ⊆ allSlots := fun x hx => mem_sigma.mpr
    ⟨mem_univ _, mem_range.mpr ((mem_range.mp (mem_sigma.mp hx).2).trans_le (hr _))⟩
  have ha : allSlots.card = M*k := by simp [allSlots]
  have hk : keep.card = ∑ t, r t := by simp [keep]
  have part : D + keep.card = M*k := by
    rw [hk, ← sum_add_distrib]
    simp [Nat.sub_add_cancel (hr _)]
  have hd : drop.card = D := by rw [card_sdiff_of_subset sub, ha]; omega
  have hcost := sum_sdiff sub (f := cost)
  have im := image_subset_image (f := expert) sub
  refine ⟨by omega, hd, by dsimp [drop]; linarith, sum_pos_iff_of_nonneg (fun x _ => hc x),
    by simp [hd, mul_comm], ?_⟩
  rw [← ssubset_iff_of_subset im]
  exact ⟨fun h => (Finset.ssubset_iff_subset_ne.mpr ⟨im, fun eq => by rw [eq] at h; omega⟩),
    card_lt_card⟩

/-- Stage errors at the actual approximate inputs propagate through the reference maps. -/
theorem composed_prefill_error_budget {X : Type*} [PseudoMetricSpace X]
    (x y : ℕ → X) (f : ℕ → X → X) (L δ : ℕ → ℝ) (t : ℕ) (h0 : x 0 = y 0)
    (hl : ∀ i, 0 ≤ L i) (ref : ∀ i, x (i+1) = f i (x i))
    (lip : ∀ i, dist (f i (x i)) (f i (y i)) ≤ L i * dist (x i) (y i))
    (localErr : ∀ i, dist (f i (y i)) (y (i+1)) ≤ δ i) :
    dist (x t) (y t) ≤ ∑ i ∈ range t, δ i * ∏ j ∈ Ico (i+1) t, L j := by
  have step (i) : dist (x (i+1)) (y (i+1)) ≤ L i * dist (x i) (y i) + δ i := by
    rw [ref]
    exact (dist_triangle _ (f i (y i)) _).trans (add_le_add (lip i) (localErr i))
  simpa [h0] using GDNContractiveQuantAndDecay.error_recurrence_unroll
    (fun i => dist (x i) (y i)) L δ hl step t


section Lightcone

variable {V : ℕ → Type*}

/-- Fetch typed values in argument order, preserving repeated logical IDs. -/
def gather (values : (i : ℕ) → V i) (ids : List ℕ) : List (Sigma V) :=
  ids.map fun j => ⟨j, values j⟩

private theorem gather_congr (x y : (i : ℕ) → V i) (ids : List ℕ)
    (h : ∀ j ∈ ids, x j = y j) : gather x ids = gather y ids :=
  List.map_congr_left fun j hj => by simp [h j hj]

/-- Roots and their transitive predecessors in one execution trace. -/
inductive Live (roots : Finset ℕ) (deps : ℕ → List ℕ) : ℕ → Prop where
  /-- A requested observable. -/
  | root {i} : i ∈ roots → Live roots deps i
  /-- A live operation reads this argument. -/
  | pred {i j} : Live roots deps i → j ∈ deps i → Live roots deps j

/-- Topological induction on typed nodes. The selector first reads its controls;
agreement there fixes every ordered, data-dependent read. The slice may leave all
other values unspecified. Its live set is the least predecessor-closed root set. -/
theorem hybrid_slice_eval_eq (roots : Finset ℕ) (controls : ℕ → List ℕ)
    (select : ℕ → List (Sigma V) → List ℕ)
    (run : (i : ℕ) → List (Sigma V) → List (Sigma V) → V i)
    (full cut : (i : ℕ) → V i) :
    let reads := fun (x : (i : ℕ) → V i) i => select i (gather x (controls i))
    let deps := fun i => controls i ++ reads full i
    (∀ i j, j ∈ deps i → j < i) →
    (∀ i, full i = run i (gather full (controls i)) (gather full (reads full i))) →
    (∀ i, Live roots deps i →
      cut i = run i (gather cut (controls i)) (gather cut (reads cut i))) →
    (∀ i, Live roots deps i → cut i = full i) ∧ (∀ i ∈ roots, cut i = full i) ∧
      ∀ P : ℕ → Prop, (∀ i ∈ roots, P i) → (∀ i j, P i → j ∈ deps i → P j) →
        ∀ i, Live roots deps i → P i := by
  intro reads deps order hf hc
  have agree (i : ℕ) : Live roots deps i → cut i = full i := by
    induction i using Nat.strong_induction_on with
    | h i ih =>
      intro live
      have prev (j) (hj : j ∈ deps i) := ih j (order i j hj) (.pred live hj)
      have ctrl := gather_congr cut full (controls i) fun j hj => prev j (List.mem_append_left _ hj)
      have sel : reads cut i = reads full i := congrArg (select i) ctrl
      rw [hc i live, hf i, ctrl, sel, gather_congr cut full (reads full i)
        (fun j hj => prev j (List.mem_append_right _ hj))]
  refine ⟨agree, fun i hi => agree i (.root hi), fun P root pred i hi => ?_⟩
  induction hi with
  | root h => exact root _ h
  | pred _ h ih => exact pred _ _ ih h

/-- Early-row phases at the terminal layer. Persistent fields are independent roots. -/
inductive Phase where
  | input | hcRead | p3HCUp | mainK | mainV | keyCache | valueCache | indexK
  | pool | partialKey | ring | query | gate | indexQ | attention | outProjection
  | inject | ffnHC | router | routedGU | routedDN | sharedFFN | terminalHC | head
  deriving DecidableEq, Repr

open Phase in
/-- Local dataflow of an early visible row. Cross-row attention reads the published cache. -/
def parents : Phase → List Phase
  | input => []
  | hcRead => [input]
  | p3HCUp => [hcRead, input]
  | mainK | mainV | indexK | query | gate | indexQ => [p3HCUp]
  | keyCache => [mainK]
  | valueCache => [mainV]
  | pool | partialKey => [indexK]
  | ring => [pool, partialKey]
  | attention => [query, gate, indexQ, keyCache, valueCache, ring]
  | outProjection => [attention]
  | inject => [input, outProjection]
  | ffnHC => [inject]
  | router | sharedFFN => [ffnHC]
  | routedGU => [router, ffnHC]
  | routedDN => [routedGU]
  | terminalHC => [inject, routedDN, sharedFFN]
  | head => [terminalHC]

/-- Add one layer of predecessors. -/
def expandPhases (s : Finset Phase) := s ∪ s.biUnion (fun p => (parents p).toFinset)

/-- The complete-pool records, unfinished pool and ring cursor are continuation data. -/
def cacheRoots : Finset Phase := {.keyCache, .valueCache, .pool, .partialKey, .ring}

/-- QSA occurs at the end of each quartet. -/
def qsaLayers := univ.filter (fun i : Fin 48 => (i.val + 1) % 4 = 0)

open HyperConnectionAndTerminalPrefill in
/-- The exact early-row closure includes the mixed HC row supplying K/V. At the
post-cache fork any earlier suffix can change while the cache and last logits agree. -/
theorem quartet_continuation_frontier {n : ℕ} {X K V I Q Ch A F M T Y : Type*}
    (input : Fin (n+1) → X)
    (publish : (i : Fin (n+1)) → (Fin (i.val+1) → X) → K × V × I)
    (full cut : (i : Fin (n+1)) →
      postCacheStages X Q (Fin (i.val+1) → K × V × I) Ch A F M T Y)
    (last : cut (Fin.last n) = full (Fin.last n)) :
    let live := expandPhases^[5] cacheRoots
    qsaLayers.card = 12 ∧ qsaLayersᶜ.card = 36 ∧ 46 ∉ qsaLayers ∧ 47 ∈ qsaLayers ∧
      live = {.input, .hcRead, .p3HCUp, .mainK, .mainV, .keyCache, .valueCache,
        .indexK, .pool, .partialKey, .ring} ∧ expandPhases live = live ∧
      (layer47Prefill input publish cut).2 (Fin.last n) =
        (layer47Prefill input publish full).2 (Fin.last n) ∧
      ∀ i, (layer47Prefill input publish cut).1 i = (layer47Prefill input publish full).1 i := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide, ?_⟩
  exact layer47_last_logit_noninterference input publish full cut last

/-- With n+1 rows the omitted suffix work is exactly the sum over the first n rows. -/
theorem last_row_suffix_savings (n : ℕ) (cost : Fin (n+1) → ℚ) (a : ℚ) (ha : 0 < a) :
    (univ.erase (Fin.last n)).card = n ∧
    (∑ i, cost i) - cost (Fin.last n) = ∑ i : Fin n, cost i.castSucc ∧
    ((n : ℚ)*a) / ((n+1)*a) = n / (n+1 : ℚ) ∧
    100 * (594/595 : ℚ) = 11880/119 := by
  refine ⟨by simp, by rw [Fin.sum_univ_castSucc]; ring, by field_simp, by norm_num⟩

/-- A terminal ordered fold reads only the selected IDs. Previously resident rows are
removed from the distinct projection charge, with all logical positions still in the fold. -/
theorem terminal_selected_value_noninterference {ι X S Y : Type*} [DecidableEq ι]
    (ids : List ι) (v v' : ι → X) (agree : ∀ i ∈ ids, v i = v' i)
    (step : S → ι × X → S) (init : S) (finish : S → Y) (resident : Finset ι) :
    let eval := fun (p : ι → X) => finish ((ids.map (fun i => (i, p i))).foldl step init)
    eval v = eval v' ∧ ids.toFinset.card = ids.dedup.length ∧
      (ids.toFinset \ resident).card = ids.dedup.length - (ids.toFinset ∩ resident).card := by
  have h : ids.map (fun i => (i, v i)) = ids.map (fun i => (i, v' i)) :=
    List.map_congr_left fun i hi => by rw [agree i hi]
  have card : ids.toFinset.card = ids.dedup.length := rfl
  exact ⟨by dsimp only; rw [h], card, by rw [card_sdiff, card, inter_comm]⟩

/-- Distinct sorted winning complete pools expand to four logical positions each.
The incomplete suffix is always selected. -/
def poolRows (L : ℕ) (pools : Finset ℕ) : Finset ℕ :=
  ((pools ×ˢ range 4).image (fun p => 4*p.1+p.2)) ∪
    ((range (L%4)).image (fun i => 4*(L/4)+i))

/-- Number of terminal value rows in a fresh visible QFN prompt. -/
def effectiveRows (L : ℕ) := 4 * min (L/4) 512 + L%4

/-- Fraction of fresh V projections saved by terminal demand. -/
def valueSaving (L : ℕ) : ℚ := ((L-effectiveRows L : ℕ) : ℚ) / L

/-- Pool expansion and the mandatory suffix give the exact cardinality at every length. -/
theorem qfn_terminal_selected_card (L : ℕ) (pools : Finset ℕ)
    (valid : ∀ p ∈ pools, p < L/4) (winners : pools.card = min (L/4) 512) :
    (poolRows L pools).card = effectiveRows L ∧ valueSaving 595 = 0 ∧
      valueSaving 2051 = 0 ∧ valueSaving 2052 = 4/2052 ∧ valueSaving 4096 = 1/2 := by
  refine ⟨?_, by norm_num [valueSaving, effectiveRows], by norm_num [valueSaving, effectiveRows],
    by norm_num [valueSaving, effectiveRows], by norm_num [valueSaving, effectiveRows]⟩
  unfold poolRows
  rw [card_union_of_disjoint, card_image_of_injOn, card_image_of_injective,
    card_product, card_range, card_range, winners, mul_comm, effectiveRows]
  · exact fun _ _ h => Nat.add_left_cancel h
  · rintro ⟨p,i⟩ hp ⟨q,j⟩ hq he
    obtain ⟨_, hi⟩ := mem_product.mp hp
    obtain ⟨_, hj⟩ := mem_product.mp hq
    change 4*p+i = 4*q+j at he
    simp only [mem_range] at hi hj
    congr 1 <;> omega
  · rw [disjoint_left]
    intro x hx hy
    obtain ⟨⟨p,i⟩, hp, rfl⟩ := mem_image.mp hx
    obtain ⟨j, _, he⟩ := mem_image.mp hy
    obtain ⟨hp, hi⟩ := mem_product.mp hp
    have := valid p hp
    have := mem_range.mp hi
    change 4*(L/4)+j = 4*p+i at he
    omega

/-- Scalar GDN at unit key/query and half decay and delta gate, in chronological order. -/
def scalarGDN (s v : ℚ) := s / 2 + (v - s / 2) / 2

private theorem zero_updates (n : ℕ) (s : ℚ) :
    (List.replicate n 0).foldl scalarGDN s = s * (1/4)^n := by
  induction n generalizing s with
  | zero => simp
  | succ n ih => rw [List.replicate_succ, List.foldl_cons, ih, pow_succ]; unfold scalarGDN; ring

/-- A pulse at any chosen position survives every remaining update, by an exact
positive dyadic amount. The scalar final readout at query one is the final state. -/
theorem gdn_final_state_depends_on_each_update {L t : ℕ} (ht : t < L) :
    let pre := List.replicate t (0 : ℚ)
    let post := List.replicate (L-1-t) (0 : ℚ)
    let rows := pre ++ [1] ++ post
    Relation.ReflTransGen (fun i j : ℕ => j = i+1) (t+1) L ∧
      (∀ s v : ℚ, GDNTreeWYAndBlockInverse.stepGDN (1/2) (1/2) (fun _ : Fin 1 => 1)
        (fun _ => (v : ℝ)) (fun _ _ => (s : ℝ)) 0 0 = (scalarGDN s v : ℝ)) ∧
      rows.length = L ∧ rows.foldl scalarGDN 0 - (pre ++ post).foldl scalarGDN 0 =
      (1/2) * (1/4)^(L-1-t) ∧ 0 < (1/2 : ℚ) * (1/4)^(L-1-t) := by
  dsimp only
  refine ⟨?_, ?_, by simp; omega, ?_, by positivity⟩
  · induction L, ht using Nat.le_induction with
    | base => exact .refl
    | succ _ _ ih => exact ih.tail rfl
  · intro s v
    simp [GDNTreeWYAndBlockInverse.stepGDN, GDNTreeWYAndBlockInverse.correction, scalarGDN]
    ring
  · simp [List.foldl_append, zero_updates, scalarGDN]

end Lightcone


section WY

open GDNFusedWYAndParallelScan

/-- Matrix with a finite row and column extent. -/
abbrev Mat (r c : ℕ) (R : Type*) := Matrix (Fin r) (Fin c) R

/-- Select value columns in any slab order. -/
def columns {r v b : ℕ} {R : Type*} (idx : Fin b → Fin v) (M : Mat r v R) : Mat r b R :=
  M.submatrix id idx

/-- Streaming allocation holds one state slab and one corrected-U slab. -/
def streamBytes (c d b : ℕ) := 4 * (d*b + c*b)

/-- Prepared factors for one WY chunk. Only the bias U₀ has value columns. -/
structure WYFactors (c d v : ℕ) (R : Type*) where
  /-- Construct a chunk from its prepared factors. -/
  mk ::
  /-- Correction multiplying the incoming state. -/
  W : Mat c d R
  /-- State contribution to readout. -/
  Q : Mat c d R
  /-- Corrected-value contribution to readout. -/
  G : Mat c c R
  /-- Corrected-value contribution to the successor. -/
  K : Mat d c R
  /-- Uncorrected values. -/
  U₀ : Mat c v R
  /-- Chunk decay on the incoming state. -/
  decay : R

/-- Form corrected U once, emit readout, then replace the incoming state. -/
def wyEmit {c d v : ℕ} {R : Type*} [Ring R] (s : Mat d v R) (x : WYFactors c d v R) :=
  let u := x.U₀ - x.W*s
  (x.Q*s + x.G*u, x.decay • s + x.K*u)

/-- Restrict the prepared values to any ordered list of value columns. -/
def slabFactors {c d v b : ℕ} {R : Type*} (idx : Fin b → Fin v) (x : WYFactors c d v R) :
    WYFactors c d b R := ⟨x.W, x.Q, x.G, x.K, columns idx x.U₀, x.decay⟩

private def slabLoop {c d v b : ℕ} {R : Type*} [Ring R] (idx : Fin b → Fin v)
    (s : Mat d b R) (outputs : List (Mat c b R)) :
    List (WYFactors c d v R) → List (Mat c b R) × Mat d b R
  | [] => (outputs.reverse, s)
  | x :: xs =>
    let (o,next) := wyEmit s (slabFactors idx x)
    slabLoop idx next (o :: outputs) xs

/-- The stream carries just its state slab and ordered output accumulator. -/
def streamSlab {c d v b : ℕ} {R : Type*} [Ring R] (idx : Fin b → Fin v)
    (s : Mat d v R) (xs : List (WYFactors c d v R)) :=
  slabLoop idx (columns idx s) [] xs

private theorem slab_loop_spec {c d v b : ℕ} {R : Type*} [Ring R] (idx : Fin b → Fin v)
    (s : Mat d v R) (rev : List (Mat c b R)) (xs : List (WYFactors c d v R)) :
    let step := fun s x => (wyEmit s x).2
    let readout := fun s x => (wyEmit s x).1
    let staged := stagedCarry step s xs
    slabLoop idx (columns idx s) rev xs =
      (rev.reverse ++ (stagedReadout readout staged.1 xs).map (columns idx), columns idx staged.2) := by
  dsimp only
  induction xs generalizing s rev with
  | nil => simp [slabLoop, stagedCarry, stagedReadout]
  | cons x xs ih =>
    rw [slabLoop]
    change slabLoop idx (columns idx (wyEmit s x).2) (columns idx (wyEmit s x).1 :: rev) xs = _
    rw [ih]
    simp [stagedCarry, stagedReadout, List.append_assoc]

/-- Every output and the final state from a slab are the corresponding columns of
full-width staged WY, for arbitrary column selection and fixed chunk boundaries.
The state-transfer ledger charges the endpoints and zero history matrices. -/
theorem wy_stream_slab_zero_history {R : Type*} [Ring R] {c d v b : ℕ}
    (idx : Fin b → Fin v) (s : Mat d v R) (xs : List (WYFactors c d v R)) :
    let step := fun s x => (wyEmit s x).2
    let readout := fun s x => (wyEmit s x).1
    let staged := stagedCarry step s xs
    streamSlab idx s xs =
      ((stagedReadout readout staged.1 xs).map (columns idx), columns idx staged.2) ∧
      streamSlab idx s xs =
        (((fusedCarryReadout step readout s xs).1).map (columns idx),
          columns idx (fusedCarryReadout step readout s xs).2) ∧
      streamBytes c d b = 4*b*(d+c) ∧
      fusedMatrixBytes (4*d^2) = (2 + 2*0)*(4*d^2) ∧
      stagedMatrixBytes xs.length (4*d^2) - fusedMatrixBytes (4*d^2) =
        2*xs.length*(4*d^2) := by
  dsimp only
  have eq := slab_loop_spec idx s [] xs
  simp only [List.reverse_nil, List.nil_append] at eq
  rw [fusedCarryReadout_eq_staged]
  exact ⟨eq, eq, by unfold streamBytes; ring, rfl, matrixBytes_saved ..⟩

/-- Literal padded inverse, two preparation tiles and three vectors, all FP32. -/
def prepBytes (c : ℕ) := 4*(c*(c+1) + 2*(8*c) + 3*c)

/-- Phase-exclusive union, rounded up to the 512-byte allocation quantum. -/
def ldsBytes (c d : ℕ) := 512 * (max 21504 (max (prepBytes c) (streamBytes c d 16)) ⌈/⌉ 512)

/-- One 256-thread block occupies four wave64s. -/
def ldsRow (c : ℕ) := (prepBytes c, streamBytes c 128 16, ldsBytes c 128,
  65536 / ldsBytes c 128, 4 * (65536 / ldsBytes c 128))

/-- LDS limits allocations from above. The table prices all four proposed sizes. -/
theorem wy_lds_capacity_and_wave_bound (c d n : ℕ) :
    prepBytes c = 4*c*(c+20) ∧
      (n ≤ 65536 / ldsBytes c d ↔ n * ldsBytes c d ≤ 65536) ∧
      ldsRow 16 = (2304,9216,21504,3,12) ∧ ldsRow 32 = (6656,10240,21504,3,12) ∧
      ldsRow 64 = (21504,12288,21504,3,12) ∧ ldsRow 128 = (75776,16384,75776,0,0) := by
  have h : 0 < ldsBytes c d := by
    unfold ldsBytes
    apply Nat.mul_pos (by decide)
    rw [← Nat.not_le]
    intro hz
    have := (ceilDiv_le_iff_le_mul (by decide : 0 < (512 : ℕ))).mp hz
    omega
  exact ⟨by unfold prepBytes; ring, Nat.le_div_iff_mul_le h, by decide, by decide,
    by decide, by decide⟩

/-- Full and partial chunks both use the scalar reference inverse schedule. -/
def intraFMAs (c d : ℕ) := d*(2*c^2+c) + c.choose 3

/-- Total intra-chunk FMAs for one launch. -/
def launchFMAs (L C d : ℕ) := (L/C)*intraFMAs C d + intraFMAs (L%C) d

/-- Live row counts, omitting a partial chunk when the length divides exactly. -/
def chunkRows (L C : ℕ) :=
  List.replicate (L/C) C ++ (if L%C = 0 then [] else [L%C])

private theorem chunk_bound (c C d : ℕ) (hc : c ≤ C) :
    intraFMAs c d ≤ c * (d*(2*C+1)+C^2) := by
  unfold intraFMAs
  calc
    _ ≤ d*(2*c^2+c) + c^3 := Nat.add_le_add_left (Nat.choose_le_pow ..) _
    _ = c*(d*(2*c+1)+c^2) := by ring
    _ ≤ _ := by gcongr

/-- KK, QK, two triangular materializations, and one FMA per increasing inverse triple.
Each live chunk contributes one carry transition. The final inequality bounds the work
by a linear function of launch length for fixed C and d. -/
theorem wy_intra_fmas_and_carry_depth (L C c d : ℕ) (hC : 0 < C) :
    let lower := c*(c-1)/2
    let incl := c*(c+1)/2
    d*(lower + incl + 2*incl) + ((range c).powersetCard 3).card = intraFMAs c d ∧
      ((chunkRows L C).map (fun r => intraFMAs r d)).sum = launchFMAs L C d ∧
      ((chunkRows L C).map (fun r => 2 * intraFMAs r d)).sum = 2 * launchFMAs L C d ∧
      (chunkRows L C).length = L ⌈/⌉ C ∧
      launchFMAs L C d ≤ L * (d*(2*C+1)+C^2) ∧ GDNTreeWYAndBlockInverse.retainedFMAs = 45760 := by
  intro lower incl
  have rect := triangle_entries_partition c
  have twice := Nat.mul_div_cancel' (Nat.two_dvd_mul_add_one c)
  have hsum : ((chunkRows L C).map (fun r => intraFMAs r d)).sum = launchFMAs L C d := by
    by_cases h : L%C = 0 <;> simp [chunkRows, launchFMAs, h, intraFMAs]
  have size := Nat.div_add_mod L C
  refine ⟨?_, hsum, ?_, ?_, ?_, GDNTreeWYAndBlockInverse.inverse_fma_counts.1⟩
  · rw [card_powersetCard, card_range]
    unfold intraFMAs
    congr 2
    change 2*incl = c*(c+1) at twice
    change incl + lower = c*c at rect
    rw [add_comm lower, rect, twice]
    ring
  · rw [← hsum]
    induction chunkRows L C with
    | nil => simp
    | cons r rs ih => simp [ih, mul_add]
  · rw [Nat.ceilDiv_eq_add_pred_div]
    have hm := Nat.mod_lt L hC
    have decomp : L+C-1 = C*(L/C)+(L%C+C-1) := by omega
    rw [decomp, Nat.mul_add_div hC]
    by_cases h : L%C = 0
    · simp [chunkRows, h, Nat.div_eq_of_lt (by omega : C-1 < C)]
    · have eq : L%C+C-1 = C+(L%C-1) := by omega
      have div : (C + (L%C-1)) / C = 1 := Nat.div_eq_of_lt_le (by omega) (by omega)
      simp [chunkRows, h, eq, div]
  · unfold launchFMAs
    calc
      _ ≤ (L/C)*(C*(d*(2*C+1)+C^2)) + (L%C)*(d*(2*C+1)+C^2) :=
        Nat.add_le_add (Nat.mul_le_mul_left _ (chunk_bound C C d le_rfl))
          (chunk_bound _ C d (Nat.mod_lt _ hC).le)
      _ = L*(d*(2*C+1)+C^2) := by rw [← Nat.mul_assoc, ← Nat.add_mul, Nat.mul_comm (L/C), size]

/-- Calibrated objective for one WY launch. -/
def wyCost (L C : ℕ) (a b : ℚ) := a * launchFMAs L C 128 + b * (L ⌈/⌉ C : ℕ)

/-- Feasible candidate sizes in the declared union layout. -/
def feasibleChunks := ({16,32,64,128} : Finset ℕ).filter fun c => ldsBytes c 128 ≤ 65536

/-- Smallest feasible minimizer, with strict comparison against smaller candidates. -/
def BestChunk (L C : ℕ) (a b : ℚ) : Prop :=
  C ∈ feasibleChunks ∧ ∀ D ∈ feasibleChunks,
    wyCost L C a b ≤ wyCost L D a b ∧ (D < C → wyCost L C a b < wyCost L D a b)

/-- Piecewise optimizer with the first breakpoint assigned to 16 and the second to 32. -/
def chunkChoice (first ratio : ℚ) : ℕ :=
  if ratio ≤ first then 16 else if ratio ≤ 556032 then 32 else 64

private theorem feasible_eq : feasibleChunks = {16,32,64} := by decide

private theorem launch_table :
    (launchFMAs 512 16 128, launchFMAs 512 32 128, launchFMAs 512 64 128) =
      (2180608,4339200,8787456) ∧
    (launchFMAs 595 16 128, launchFMAs 595 32 128, launchFMAs 595 64 128) =
      (2524017,4977417,9981705) := by
  norm_num [launchFMAs, intraFMAs, Nat.choose_eq_descFactorial_div_factorial,
    Nat.descFactorial, Nat.factorial]

/-- Pairwise signed work differences characterize the minimum. The two launch lengths
have different first breakpoints, and the actual 512-row WY launch has 32,16,8 carries. -/
theorem wy_optimal_chunk_crossover (L C : ℕ) (a b : ℚ) (ha : 0 < a) (_hb : 0 ≤ b) :
    ((∀ D ∈ feasibleChunks, wyCost L C a b ≤ wyCost L D a b) ↔
      ∀ D ∈ feasibleChunks, a*((launchFMAs L C 128 : ℚ)-launchFMAs L D 128) ≤
        b*((L ⌈/⌉ D : ℕ)-(L ⌈/⌉ C : ℕ) : ℚ)) ∧
    BestChunk 512 (chunkChoice 134912 (b/a)) a b ∧
    BestChunk 595 (chunkChoice (2453400/19) (b/a)) a b ∧
    (launchFMAs 512 16 128, 512 ⌈/⌉ 16, launchFMAs 512 32 128, 512 ⌈/⌉ 32,
      launchFMAs 512 64 128, 512 ⌈/⌉ 64) = (2180608,32,4339200,16,8787456,8) := by
  obtain ⟨t,u⟩ := launch_table
  simp only [Prod.mk.injEq] at t u
  refine ⟨forall_congr' fun D => forall_congr' fun _ => ?_, ?_, ?_, ?_⟩
  · unfold wyCost
    constructor <;> intro h <;> linarith
  · unfold chunkChoice
    simp only [div_le_iff₀ ha]
    split_ifs <;> simp_all [BestChunk, feasible_eq, wyCost, Nat.ceilDiv_eq_add_pred_div] <;>
      constructor <;> (repeat' constructor) <;> linarith
  · unfold chunkChoice
    simp only [div_le_iff₀ ha]
    split_ifs <;> simp_all [BestChunk, feasible_eq, wyCost, Nat.ceilDiv_eq_add_pred_div] <;>
      norm_num at * <;> constructor <;> (repeat' constructor) <;> linarith
  · simp [t, Nat.ceilDiv_eq_add_pred_div]

end WY


section PackedDot

/-- Exact real values in the zero-or-normal binary16 contract. Word-level conversion
additionally uses the round-trip condition below, including the sign of zero. -/
def HalfNormalOrZero (x : ℝ) : Prop :=
  x = 0 ∨ ∃ (m : ℕ) (e : ℤ), 1024 ≤ m ∧ m < 2048 ∧ -14 ≤ e ∧ e ≤ 15 ∧
    |x| = m * (2 : ℝ) ^ (e-10)

/-- Two adjacent contributions, each carrying both source operands. -/
abbrev DotPair (X : Type*) := (X × X) × (X × X)

/-- The scalar instruction stream in its original accumulation order. -/
def unpackPairs {X : Type*} (xs : List (DotPair X)) :=
  xs.flatMap fun p => [p.1, p.2]

private theorem pair_sum {X : Type*} (xs : List (DotPair X)) (prod : X × X → ℝ) :
    ((unpackPairs xs).map prod).sum = (xs.map (fun p => prod p.1 + prod p.2)).sum := by
  induction xs with
  | nil => rfl
  | cons p ps ih => simpa [unpackPairs, add_assoc] using congrArg (prod p.1 + prod p.2 + ·) ih

/-- Pairing preserves real contraction and doubles products per issued instruction.
For words the contract covers both operand streams and the two reference accumulator
updates on reachable states. A scalar issue or conversion bottleneck is outside this model. -/
theorem packed_dot2_work_and_exactness_contract {X Half Acc : Type*} (xs : List (DotPair X))
    (value : X → ℝ) (pack : X → Half) (restore : Half → X)
    (scalar : Acc → X → X → Acc) (dot : Acc → DotPair Half → Acc) (reachable : Acc → Prop)
    (init : Acc) (hi : reachable init)
    (lossless : ∀ p ∈ xs, ∀ x ∈ [p.1.1,p.1.2,p.2.1,p.2.2],
      HalfNormalOrZero (value x) ∧ restore (pack x) = x)
    (contract : ∀ s a b c d, reachable s →
      dot s ((a,b),(c,d)) = scalar (scalar s (restore a) (restore b)) (restore c) (restore d))
    (closed : ∀ s a b, reachable s → reachable (scalar s a b)) (issue : ℚ) (rate : 0 < issue) :
    let prod := fun (p : X × X) => value p.1 * value p.2
    let packed := fun (s : Acc) (p : DotPair X) =>
      dot s ((pack p.1.1, pack p.1.2), (pack p.2.1, pack p.2.2))
    ((unpackPairs xs).map prod).sum = (xs.map (fun p => prod p.1 + prod p.2)).sum ∧
      (unpackPairs xs).length = 2*xs.length ∧ (2*issue)/issue = 2 ∧
      xs.foldl packed init = (unpackPairs xs).foldl (fun s p => scalar s p.1 p.2) init := by
  intro prod packed
  refine ⟨pair_sum .., ?_, by field_simp, ?_⟩
  · simp [unpackPairs, Nat.mul_comm]
  · induction xs generalizing init with
    | nil => rfl
    | cons p ps ih =>
      have hp (x) (hx : x ∈ [p.1.1,p.1.2,p.2.1,p.2.2]) :=
        (lossless p (by simp) x hx).2
      have h : packed init p = scalar (scalar init p.1.1 p.1.2) p.2.1 p.2.2 := by
        simp [packed, contract _ _ _ _ _ hi, hp _ (by simp : p.1.1 ∈ _),
          hp _ (by simp : p.1.2 ∈ _), hp _ (by simp : p.2.1 ∈ _), hp _ (by simp : p.2.2 ∈ _)]
      simp only [List.foldl_cons, h, unpackPairs, List.flatMap_cons, List.cons_append,
        List.nil_append]
      exact ih _ (closed _ _ _ (closed _ _ _ hi))
        (fun q hq => lossless q (List.mem_cons_of_mem _ hq))

end PackedDot

section Dispatch

/-- Eight retained multiplicity buckets, numbered light to heavy. Empty experts emit no tiles. -/
def moeBucket (m : ℕ) :=
  if m ≤ 1 then 0 else if m ≤ 2 then 1 else if m ≤ 4 then 2 else if m ≤ 7 then 3
  else if m ≤ 11 then 4 else if m ≤ 15 then 5 else if m ≤ 31 then 6 else 7

/-- Tile identifiers are an expert together with its local tile ordinal. -/
abbrev Tile (E : ℕ) := Σ _ : Fin E, ℕ

/-- The finite issue set before reordering by multiplicity. -/
def tileSet {E : ℕ} (m : Fin E → ℕ) (u : ℕ) : Finset (Tile E) :=
  univ.sigma fun e => range (m e ⌈/⌉ u)

/-- The issue directory uses a stable heavy-bucket-first sort. -/
noncomputable def directory {E : ℕ} (m : Fin E → ℕ) (u : ℕ) : List (Tile E) :=
  (tileSet m u).toList.mergeSort fun a b => decide (moeBucket (m b.1) ≤ moeBucket (m a.1))

/-- Replay the write to a single original slot, using its unique owning tile. -/
def slotRead {T X : Type*} [DecidableEq T] (owner : T) (value initial : X) : List T → X
  | [] => initial
  | t :: ts => if owner = t then value else slotRead owner value initial ts

private theorem slotRead_mem {T X : Type*} [DecidableEq T] (owner : T) (v z : X)
    (ts : List T) (hm : owner ∈ ts) : slotRead owner v z ts = v := by
  induction ts with
  | nil => simp at hm
  | cons t ts ih =>
    by_cases h : owner = t <;> simp_all [slotRead]

/-- Quotient and remainder invert each route's unique tile. A directory permutation
can change issue order while preserving every slot and the entire ordered final fold. -/
theorem heavy_first_directory_exact_cover {E X S : Type*}
    {N : ℕ} (m : Fin N → ℕ) (u : ℕ) (hu : 0 < u)
    (order : List (Tile N)) (perm : order.Perm (directory m u))
    (slots : List E) (expert : E → Fin N) (ordinal : E → ℕ)
    (valid : ∀ x, ordinal x < m (expert x)) (val init : E → X) (fold : S → X → S) (s : S) :
    let owner := fun x => (⟨expert x, ordinal x / u⟩ : Tile N)
    (directory m u).Nodup ∧ (directory m u).length = ∑ e, (m e ⌈/⌉ u) ∧
      (directory m u).Pairwise (fun a b => moeBucket (m b.1) ≤ moeBucket (m a.1)) ∧
      (∀ e i, i < m e → ∃! j, (⟨e,j⟩ : Tile N) ∈ directory m u ∧
        j*u ≤ i ∧ i < min ((j+1)*u) (m e)) ∧
      (slots.map (fun x => slotRead (owner x) (val x) (init x) order)).foldl fold s =
        (slots.map val).foldl fold s := by
  intro owner
  have perm' := List.mergeSort_perm (tileSet m u).toList
    (fun a b => decide (moeBucket (m b.1) ≤ moeBucket (m a.1)))
  have mem (e j) : (⟨e,j⟩ : Tile N) ∈ directory m u ↔ j < m e ⌈/⌉ u := by
    rw [directory, perm'.mem_iff]
    simp [tileSet]
  have live (e i) (h : i < m e) : (⟨e,i/u⟩ : Tile N) ∈ directory m u := by
    apply (mem ..).mpr
    apply (Nat.div_lt_iff_lt_mul hu).mpr
    exact h.trans_le (by simpa [Nat.mul_comm] using ((ceilDiv_le_iff_le_mul hu).mp (le_refl (m e ⌈/⌉ u))))
  refine ⟨perm'.nodup_iff.mpr (nodup_toList _), perm'.length_eq.trans (by simp [tileSet]), ?_,
    fun e i hi => ⟨i/u, ⟨live e i hi, Nat.div_mul_le_self ..,
      lt_min ((Nat.div_lt_iff_lt_mul hu).mp (Nat.lt_succ_self _)) hi⟩, ?_⟩, ?_⟩
  · simpa [directory] using List.pairwise_mergeSort
      (le := fun a b : Tile N => decide (moeBucket (m b.1) ≤ moeBucket (m a.1)))
      (by simp only [decide_eq_true_eq]; exact fun _ _ _ hab hbc => hbc.trans hab)
      (by simpa only [Bool.or_eq_true, decide_eq_true_eq] using fun a b : Tile N =>
        le_total (moeBucket (m b.1)) (moeBucket (m a.1))) (tileSet m u).toList
  · rintro j ⟨_, lo, high⟩
    have := (Nat.le_div_iff_mul_le hu).mpr lo
    have := (Nat.div_lt_iff_lt_mul hu).mpr (lt_min_iff.mp high).1
    omega
  · congr 1
    exact List.map_congr_left fun x _ => slotRead_mem _ _ _ _ (perm.mem_iff.mpr (live _ _ (valid x)))

/-- Calibrated MT16 padding and issue costs. -/
def tiledCost (p u : ℚ) (m : ℕ) :=
  let n : ℚ := (m ⌈/⌉ 16 : ℕ)
  p*(16*n-m) + u*n

/-- Signed comparison at every multiplicity and the first winning integer in one tile.
Intersecting with the live one-tile interval also detects an empty winning region. -/
theorem mt16_gemv_crossover (p u v : ℚ) (_hp : 0 ≤ p) (_hu : 0 ≤ u) (_hv : 0 ≤ v)
    (hd : 0 < p+v) (m : ℕ) :
    let start := max 1 ⌈(16*p+u)/(p+v)⌉₊
    (tiledCost p u m ≤ v*m ↔ (m ⌈/⌉ 16 : ℕ)*(16*p+u) ≤ m*(p+v)) ∧
      (∀ j ∈ Icc 1 16, tiledCost p u j ≤ v*j ↔ start ≤ j) ∧
      ((∃ j ∈ Icc 1 16, tiledCost p u j ≤ v*j) ↔ start ≤ 16) := by
  intro start
  have comp (n : ℕ) : tiledCost p u n ≤ v*n ↔
      (n ⌈/⌉ 16 : ℕ)*(16*p+u) ≤ n*(p+v) := by
    unfold tiledCost
    constructor <;> intro h <;> linarith
  have oneTile (j) (hj : j ∈ Icc 1 16) :
      tiledCost p u j ≤ v*j ↔ start ≤ j := by
    obtain ⟨lo,hi⟩ := mem_Icc.mp hj
    have hn : j ⌈/⌉ 16 = 1 := by rw [Nat.ceilDiv_eq_add_pred_div]; omega
    rw [comp, hn, Nat.cast_one, one_mul, ← div_le_iff₀ hd, ← Nat.ceil_le]
    simp [lo, start]
  have es : (∃ j ∈ Icc 1 16, tiledCost p u j ≤ v*j) ↔ start ≤ 16 := by
    constructor
    · rintro ⟨j,hj,h⟩
      exact ((oneTile j hj).mp h).trans (mem_Icc.mp hj).2
    · intro h
      exact ⟨16, by decide, (oneTile 16 (by decide)).mpr h⟩
  exact ⟨comp m, oneTile, es⟩


/-- The signed change at threshold m is charged once for each expert of size m. -/
def switchGain (h : ℕ → ℕ) (T V : ℕ → ℚ) (m : ℕ) := h m * (V m - T m)

/-- Offset r represents threshold r+1, including the all-tiled endpoint at offset zero. -/
def splitPrice (h : ℕ → ℕ) (T V : ℕ → ℚ) (N r : ℕ) :=
  (∑ i ∈ range N, (h (i+1) : ℚ) * T (i+1)) +
    ∑ i ∈ range r, switchGain h T V (i+1)

/-- Running price, best price and earliest best offset. A tie keeps the earlier offset. -/
def priceScan (base : ℚ) (gain : ℕ → ℚ) : ℕ → ℚ × ℚ × ℕ
  | 0 => (base,base,0)
  | n+1 =>
    let (current,best,idx) := priceScan base gain n
    let next := current + gain n
    if next < best then (next,next,n+1) else (next,best,idx)

private theorem priceScan_spec (base : ℚ) (gain : ℕ → ℚ) (n : ℕ) :
    let p := fun r => base + ∑ i ∈ range r, gain i
    let (cur,best,idx) := priceScan base gain n
    cur = p n ∧ idx ≤ n ∧ best = p idx ∧
      ∀ r ≤ n, best ≤ p r ∧ (r < idx → best < p r) := by
  induction n with
  | zero => simp [priceScan]
  | succ n ih =>
    dsimp only at ih ⊢
    rcases hs : priceScan base gain n with ⟨cur, b, i⟩
    rw [hs] at ih
    dsimp only at ih
    obtain ⟨hc, hi, hb, optimal⟩ := ih
    have next : cur + gain n = base + ∑ j ∈ range (n+1), gain j := by
      rw [sum_range_succ, hc, add_assoc]
    simp only [priceScan, hs]
    split
    · rename_i win
      refine ⟨next, le_rfl, next, fun r hr => ?_⟩
      rcases Nat.eq_or_lt_of_le hr with rfl | hr
      · exact ⟨next.le, fun h => (Nat.lt_irrefl _ h).elim⟩
      · have lt := win.trans_le (optimal r (by omega)).1
        exact ⟨lt.le, fun _ => lt⟩
    · rename_i lose
      refine ⟨next, Nat.le_succ_of_le hi, hb, fun r hr => ?_⟩
      rcases Nat.eq_or_lt_of_le hr with rfl | hr
      · exact ⟨(le_of_not_gt lose).trans next.le, fun h => by omega⟩
      · exact optimal r (by omega)

/-- Per-expert benchmark trace for the strict threshold gap. -/
def splitFixture (f : ℕ → ℚ) := ([3,8,12,16,17,32].map f).sum

/-- The prefix scan returns the earliest optimal threshold and the signed increment
is exact. Independent choices attain the sum of the cheaper bin costs. On the concrete
six-expert trace even the best threshold is strictly more expensive. -/
theorem histogram_optimal_split (h : ℕ → ℕ) (T V : ℕ → ℚ) (N : ℕ) :
    let J := splitPrice h T V N
    let idx := (priceScan (J 0) (fun i => switchGain h T V (i+1)) N).2.2
    let cost := fun (small : ℕ → Bool) =>
      ∑ i ∈ range N, (h (i+1) : ℚ) * (if small (i+1) then V (i+1) else T (i+1))
    let free := ∑ i ∈ range N, (h (i+1) : ℚ) * min (T (i+1)) (V (i+1))
    (∀ r ≤ N, J r = cost (fun m => decide (m < r+1))) ∧
      (∀ r, J (r+1)-J r = switchGain h T V (r+1)) ∧
      idx ≤ N ∧ (∀ r ≤ N, J idx ≤ J r ∧ (r < idx → J idx < J r)) ∧
      (∀ small, free ≤ cost small) ∧ free = cost (fun m => decide (V m < T m)) ∧
      (∀ s : Fin 33, 49/2 ≤ splitFixture (fun m => if m < s.val+1 then m/2 else tiledCost 1 0 m)) ∧
      splitFixture (fun m => if m < 9 then m/2 else tiledCost 1 0 m) = 49/2 ∧
      splitFixture (fun m => min (tiledCost 1 0 m) (m/2)) = 18 := by
  intro J idx cost free
  have scan := priceScan_spec (J 0) (fun i => switchGain h T V (i+1)) N
  change _ ∧ idx ≤ N ∧ _ ∧ _ at scan
  have price (r) : J 0 + (∑ i ∈ range r, switchGain h T V (i+1)) = J r := by
    simp [J, splitPrice]
  simp only [price] at scan
  obtain ⟨_, hi, hb, opt⟩ := scan
  rw [hb] at opt
  refine ⟨fun r hr => ?_, fun r => ?_, hi, opt, fun small => ?_, ?_,
    by decide +kernel, by decide +kernel, by decide +kernel⟩
  · have filter : (range N).filter (fun i => i < r) = range r := by
      ext i
      simp only [mem_filter, mem_range]
      omega
    change (_ + ∑ i ∈ range r, switchGain h T V (i+1)) = _
    rw [← filter, sum_filter, ← sum_add_distrib]
    apply sum_congr rfl
    intro i _
    by_cases hlt : i < r
    · simp [switchGain, hlt]; ring
    · simp [hlt]
  · simp [J, splitPrice, sum_range_succ]
  · exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left
      (by split <;> simp : min (T (i+1)) (V (i+1)) ≤ _) (by positivity)
  · apply sum_congr rfl
    intro i _
    by_cases hlt : V (i+1) < T (i+1)
    · simp [hlt, min_eq_right hlt.le]
    · simp [hlt, min_eq_left (le_of_not_gt hlt)]


/-- Balanced and capped rank-one Zipf multiplicities for the full dispatch. -/
def balancedDegrees := List.replicate 194 11 ++ List.replicate 318 12

/-- The two exceptional ranks restore the target total after integer truncation. -/
def zipfDegrees := (List.range' 1 512).map fun e =>
  min 595 (962/e) + if e = 3 ∨ e = 9 then 1 else 0

/-- Useful small-route mass and padding, both counted in route slots. -/
def smallMass (ms : List ℕ) (s : ℕ) := (ms.filter (· < s)).sum

/-- Issued minus useful slots, summed independently within each expert. -/
def mt16Padding (ms : List ℕ) := (ms.map fun m => 16*(m ⌈/⌉ 16)-m).sum

/-- Consecutive slots for each expert, wrapping around the M token IDs. -/
def cyclicGroups (M start : ℕ) : List ℕ → List (List ℕ)
  | [] => []
  | m :: ms => ((List.range' start m).map (· % M)) :: cyclicGroups M (start+m) ms

private theorem groups_flat (M start : ℕ) (ms : List ℕ) :
    (cyclicGroups M start ms).flatten = (List.range' start ms.sum).map (· % M) := by
  induction ms generalizing start with
  | nil => rfl
  | cons m ms ih => simp [cyclicGroups, ih, ← List.map_append]

private theorem groups_spec (M start : ℕ) (ms : List ℕ) (bound : ∀ m ∈ ms, m ≤ M) :
    (cyclicGroups M start ms).map List.length = ms ∧
      ∀ g ∈ cyclicGroups M start ms, g.Nodup := by
  induction ms generalizing start with
  | nil => simp [cyclicGroups]
  | cons m ms ih =>
    obtain ⟨len, nodup⟩ := ih (start+m) (fun n hn => bound n (by simp [hn]))
    refine ⟨by simp [cyclicGroups, len], ?_⟩
    intro g hg
    rcases List.mem_cons.mp hg with rfl | hg
    · rw [List.range'_eq_map_range, List.map_map]
      refine (List.nodup_range).map_on fun i hi j hj he => ?_
      exact (Nat.ModEq.add_left_cancel' start he).eq_of_lt_of_lt
        ((List.mem_range.mp hi).trans_le (bound m (by simp)))
        ((List.mem_range.mp hj).trans_le (bound m (by simp)))
    · exact nodup g hg

private theorem rotation_count (M k t : ℕ) (ht : t < M) :
    ((List.range' 0 (k*M)).map (· % M)).count t = k := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Nat.succ_mul, ← List.range'_append_1, List.map_append, List.count_append, ih]
    have eq : ((List.range' (0+k*M) M).map (· % M)) = List.range M := by
      rw [List.range'_eq_map_range, List.map_map]
      conv_rhs => rw [← List.map_id (l := List.range M)]
      apply List.map_congr_left
      intro i hi
      simp [Nat.add_mod, Nat.mod_eq_of_lt (List.mem_range.mp hi)]
    rw [eq, List.count_eq_one_of_mem List.nodup_range (List.mem_range.mpr ht)]

private theorem realizable (ms : List ℕ) (tot : ms.sum = 5950) (bound : ∀ m ∈ ms, m ≤ 595) :
    let groups := cyclicGroups 595 0 ms
    groups.map List.length = ms ∧ (∀ g ∈ groups, g.Nodup) ∧
      ∀ t < 595, groups.flatten.count t = 10 := by
  obtain ⟨len, nodup⟩ := groups_spec 595 0 ms bound
  exact ⟨len, nodup, fun t ht => by rw [groups_flat, tot]; exact rotation_count 595 10 t ht⟩

/-- Independent other tokens hit the tagged expert with probability p. -/
def taggedTerm (n cutoff : ℕ) (p : ℚ) (hits : ℕ) :=
  if hits ≤ cutoff then p^hits * (1-p)^(n-hits) else 0

private theorem tagged_binomial (n cutoff : ℕ) (p : ℚ) :
    (∑ S : Finset (Fin n), taggedTerm n cutoff p S.card) =
      ∑ j ∈ range (n+1), (n.choose j : ℚ) * taggedTerm n cutoff p j := by
  simpa using sum_powerset_apply_card (taggedTerm n cutoff p) (x := (univ : Finset (Fin n)))

/-- Inclusion probability of one expert in a uniformly drawn k-subset. -/
def subsetHit {E : ℕ} (k : ℕ) (e : Fin E) : ℚ :=
  let choices := (univ : Finset (Fin E)).powersetCard k
  ((choices.filter ({e} ⊆ ·)).card : ℚ) / choices.card

private theorem subset_hit {n k : ℕ} (hk : k ≤ n) (e : Fin (n+1)) :
    subsetHit (k+1) e = (k+1 : ℚ)/(n+1) := by
  dsimp only [subsetHit]
  rw [card_filter_powersetCard_subset _ _ _ (subset_univ _) (by simp),
    card_powersetCard, card_univ, Fintype.card_fin, card_singleton, Nat.add_one_sub_one,
    Nat.add_one_sub_one]
  have hp : 0 < (n+1).choose (k+1) := Nat.choose_pos (by omega)
  rw [div_eq_div_iff (by exact_mod_cast hp.ne') (by positivity)]
  have eq := Nat.add_one_mul_choose_eq n k
  exact_mod_cast (by simpa only [Nat.mul_comm (n+1), Nat.mul_comm (k+1)] using eq :
    n.choose k * (n+1) = (k+1) * (n+1).choose (k+1))

/-- The probability of a specified hit pattern across independent uniform dispatches.
Each factor counts actual admissible subsets at that token. -/
def patternMass {X : Type*} [DecidableEq X] {n : ℕ}
    (choices hits : Finset X) (pattern : Finset (Fin n)) : ℚ :=
  let traces := Fintype.piFinset (fun i => if i ∈ pattern then hits else choices \ hits)
  (traces.card : ℚ) / (choices.card : ℚ)^n

private theorem pattern_mass {X : Type*} [DecidableEq X] {n : ℕ} (C A : Finset X)
    (sub : A ⊆ C) (pos : 0 < C.card) (S : Finset (Fin n)) :
    let p := (A.card : ℚ)/C.card
    patternMass C A S = p^S.card * (1-p)^(n-S.card) := by
  intro p
  have hC : (C.card : ℚ) ≠ 0 := by exact_mod_cast pos.ne'
  have hq : 1-p = ((C \ A).card : ℚ)/C.card := by
    rw [card_sdiff_of_subset sub, Nat.cast_sub (card_le_card sub)]
    dsimp [p]
    field_simp
  have size : S.card ≤ n := by simpa using S.card_le_univ
  dsimp only [patternMass]
  rw [Fintype.card_piFinset]
  have prod : (∏ i : Fin n, (if i ∈ S then A else C \ A).card) =
      A.card^S.card * (C \ A).card^(n-S.card) := by
    change (∏ i : Fin n, (S.piecewise (fun _ => A) (fun _ => C \ A) i).card) = _
    have commute (i : Fin n) :
        (S.piecewise (fun _ => A) (fun _ => C \ A) i).card =
        S.piecewise (fun _ => A.card) (fun _ => (C \ A).card) i := by
      by_cases hi : i ∈ S <;> simp [Finset.piecewise, hi]
    simp_rw [commute]
    rw [prod_piecewise]
    simp [card_sdiff_of_subset (subset_univ S)]
  rw [prod, Nat.cast_mul, Nat.cast_pow, Nat.cast_pow, hq]
  dsimp only [p]
  rw [div_pow, div_pow, div_mul_div_comm, ← pow_add, Nat.add_sub_of_le size]

/-- Conditional small-route probability for a tagged expert. Each other token chooses
a uniform k-subset. Summing disjoint hit patterns counts those with at most cutoff hits. -/
def uniformTaggedSmall {E : ℕ} (k n cutoff : ℕ) (e : Fin E) : ℚ :=
  let C := (univ : Finset (Fin E)).powersetCard k
  let A := C.filter ({e} ⊆ ·)
  ∑ S : Finset (Fin n), if S.card ≤ cutoff then patternMass C A S else 0

private theorem uniform_tagged {n k : ℕ} (hk : k ≤ n) (e : Fin (n+1)) (rows cutoff : ℕ) :
    uniformTaggedSmall (k+1) rows cutoff e =
      ∑ j ∈ range (rows+1), (rows.choose j : ℚ) *
        taggedTerm rows cutoff ((k+1 : ℚ)/(n+1)) j := by
  rw [← tagged_binomial]
  apply sum_congr rfl
  intro S _
  have pos : 0 < ((univ : Finset (Fin (n+1))).powersetCard (k+1)).card := by
    simp only [card_powersetCard, card_univ, Fintype.card_fin]
    exact Nat.choose_pos (by omega)
  rw [pattern_mass _ _ (filter_subset ..) pos]
  change (if S.card ≤ cutoff then
    (subsetHit (k+1) e)^S.card * (1-subsetHit (k+1) e)^(rows-S.card) else 0) = _
  rw [subset_hit hk]
  rfl

/-- The route-weighted histogram identity, two realizable fixtures, and their padding.
For independent uniform ten-subsets the tagged route has 594 independent other tokens
and is small exactly when at most 14 hit its expert. -/
theorem uniform_and_zipf_small_route_mass {E : ℕ} (m : Fin E → ℕ) (s : ℕ)
    (_positive : 0 < ∑ e, m e) :
    let sizes := univ.image m
    let h := fun j => (univ.filter (fun e => m e = j)).card
    ((∑ e : Fin E, if m e < s then m e else 0 : ℕ) : ℚ) / (∑ e, m e : ℕ) =
      ((∑ j ∈ sizes, if j < s then j*h j else 0 : ℕ) : ℚ) / (∑ j ∈ sizes, j*h j : ℕ) ∧
      5950 / 512 = (11 : ℕ) ∧ 5950 % 512 = (318 : ℕ) ∧
      (∀ a b : ℕ, a+b = 512 → 11*a+12*b = 5950 → a = 194 ∧ b = 318) ∧
      (balancedDegrees.sum, smallMass balancedDegrees 16, mt16Padding balancedDegrees) =
        (5950,5950,2242) ∧
      (zipfDegrees.sum, smallMass zipfDegrees 16, mt16Padding zipfDegrees) = (5950,1837,5858) ∧
      (∀ ms ∈ [balancedDegrees,zipfDegrees], let groups := cyclicGroups 595 0 ms
        groups.map List.length = ms ∧ (∀ g ∈ groups, g.Nodup) ∧
          ∀ t < 595, groups.flatten.count t = 10) ∧
      smallMass [16,16] 16 = 0 ∧ smallMass [17,15] 16 = 15 ∧
      (let ms := List.replicate 10 595 ++ List.replicate 502 0
       (ms.length, ms.sum, smallMass ms 16) = (512,5950,0)) ∧
      (830/5950 : ℚ) = 83/595 ∧ (∀ e : Fin 512, subsetHit 10 e = 10/512) ∧
      ∀ e : Fin 512, uniformTaggedSmall 10 594 14 e =
        ∑ j ∈ range 15, ((594 : ℕ).choose j : ℚ) * (10/512 : ℚ)^j * (1-10/512)^(594-j) := by
  intro sizes h
  have group (f : ℕ → ℕ) :
      (∑ j ∈ sizes, h j * f j) = ∑ e, f (m e) := by
    simpa [h, sizes] using sum_fiberwise_of_maps_to' (s := univ) (g := m)
      (fun e he => mem_image_of_mem m he) f
  have small := group (fun j => if j < s then j else 0)
  have total := group id
  simp only [id_eq] at total
  simp_rw [mul_ite, mul_zero, Nat.mul_comm (h _) _] at small
  simp_rw [Nat.mul_comm (h _) _] at total
  have bal : (balancedDegrees.sum, smallMass balancedDegrees 16, mt16Padding balancedDegrees) =
      (5950,5950,2242) := by decide +kernel
  have zip : (zipfDegrees.sum, smallMass zipfDegrees 16, mt16Padding zipfDegrees) =
      (5950,1837,5858) := by decide +kernel
  refine ⟨by rw [small, total], by decide, by decide, by intros; omega, bal, zip, ?_,
    by decide, by decide, by decide +kernel, by norm_num,
    fun e => by convert subset_hit (n := 511) (k := 9) (by decide) e using 1; norm_num, ?_⟩
  swap
  · intro e
    have eq := uniform_tagged (n := 511) (k := 9) (by decide) e 594 14
    norm_num only [Nat.cast_ofNat, Nat.reduceAdd, Nat.reducePow, Nat.cast_add] at eq
    rw [eq]
    have filter : (range 595).filter (fun j => j ≤ 14) = range 15 := by
      ext i
      simp only [mem_filter, mem_range]
      omega
    simp only [taggedTerm, mul_ite, mul_zero, ← sum_filter, filter, mul_assoc]
    norm_num
  intro ms hm
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
  rcases hm with rfl | rfl
  · exact realizable balancedDegrees (by decide +kernel) (by decide +kernel)
  · apply realizable zipfDegrees (by decide +kernel)
    intro n hn
    obtain ⟨j, _, rfl⟩ := List.mem_map.mp hn
    split <;> rename_i hj
    · rcases hj with rfl | rfl <;> decide
    · omega

open MoEPrefetchAndExactSuperaccumulators in
/-- Early-score prefetch covers the adaptively retained ordered slots; version-correct
fetches preserve their fold. One independent transfer hides exactly the smaller duration. -/
theorem lookahead_prefetch_preserves_adaptive_fold {E k : ℕ} {X S : Type*}
    (A B : Finset (Fin E)) (a z : Fin E → ℝ) (t η : ℝ) (count : A.card = k)
    (high : ∀ e ∈ A, t ≤ a e) (drift : ∀ e, |z e-a e| ≤ η) (top : isTopK z k B)
    (slots : List (Fin E)) (selected : ∀ e ∈ slots, e ∈ B) (r : ℕ)
    (base prefetched : Fin E → X) (correct : ∀ e, t-2*η ≤ a e → prefetched e = base e)
    (fold : S → X → S) (init : S) (p h : ℚ) (_hp : 0 ≤ p) (_hh : 0 ≤ h) :
    (∀ e ∈ slots.take r, t-2*η ≤ a e) ∧
      ((slots.take r).map prefetched).foldl fold init = ((slots.take r).map base).foldl fold init ∧
      max 0 (p-h) = p-min p h ∧ p-max 0 (p-h) = min p h := by
  have covers (e) (he : e ∈ slots.take r) :=
    (lookahead_candidate_superset A a z t η count high drift).2 B top e
      (selected e (List.mem_of_mem_take he))
  refine ⟨covers, congrArg (fun xs => List.foldl fold init xs)
    (List.map_congr_left fun e he => correct e (covers e he)), ?_⟩
  rcases le_total p h with le | le
  · simp [min_eq_left le, max_eq_left (sub_nonpos.mpr le)]
  · simp [min_eq_right le, max_eq_right (sub_nonneg.mpr le)]

end Dispatch


section Counterexamples

/-- Two selected logical rows with the ordinary real softmax over both scores. -/
noncomputable def twoRowRead (q : ℝ) (key value : Fin 2 → ℝ) :=
  (∑ i, Real.exp (q * key i) * value i) / (∑ i, Real.exp (q * key i))

/-- The identity residual injection in layer 46 can write an early coordinate needed
by both layer-47 cache projections and even by the terminal-only readout. -/
theorem layer46_ffn_drop_changes_continuation :
    let residual : Fin 2 → ℝ := 0
    let ffn : Fin 2 → ℝ := ![1,0]
    let keep := residual + id ffn
    let bypass := residual
    let cache := fun (rows : Fin 2 → ℝ) i => (rows i, rows i)
    cache keep 0 = (1,1) ∧ cache bypass 0 = (0,0) ∧
      keep 1 = bypass 1 ∧
      twoRowRead 0 (fun i => (cache keep i).1) (fun i => (cache keep i).2) = 1/2 ∧
      twoRowRead 0 (fun i => (cache bypass i).1) (fun i => (cache bypass i).2) = 0 := by
  norm_num [twoRowRead, Fin.sum_univ_two]

/-- Opposed experts double the renormalized error and tail distance. For coincident
experts renormalization is exact and dropping leaves the full tail-mass bias. -/
theorem renorm_reversal_and_drop_bias {d : ℕ} (q R : ℝ) (hq : 0 < q) (hq' : q ≤ 1/2)
    (hR : 0 < R) (u : Output d) (hu : ‖u‖ = 1) :
    let v := R • u
    let h := (1-q) • v
    let z := (1-q)⁻¹ • h
    let opposed := h + q • (-v)
    let same := h + q • v
    ‖opposed-h‖ = q*R ∧ ‖opposed-z‖ = 2*q*R ∧
      ‖-v‖ = R ∧ ‖-v-z‖ = 2*R ∧ same = z ∧ same-h = (q*R) • u := by
  intro v h z opposed same
  have hm : 1-q ≠ 0 := by linarith
  have hz : z = v := by simp [z, h, smul_smul, hm]
  have nv : ‖v‖ = R := by simp [v, norm_smul, abs_of_pos hR, hu]
  have ho : opposed-v = (-(2*q)) • v := by dsimp [opposed, h]; module
  have hd : -v-v = (-2 : ℝ) • v := by module
  rw [hz, ho, hd]
  refine ⟨?_, ?_, by simpa using nv, ?_, ?_, ?_⟩
  · simp [opposed, norm_smul, abs_of_pos hq, nv]
  · simp [norm_smul, abs_of_pos hq, nv]
  · norm_num [norm_smul, nv]
  · dsimp [same, h]
    module
  · simp [same, v, smul_smul]

/-- The padded inverse alone exceeds the CU budget at 128 rows. -/
theorem wy128_retained_layout_over_capacity :
    4*128*129 = (66048 : ℕ) ∧ 65536 < 4*128*129 ∧ prepBytes 128 = 75776 ∧
      prepBytes 128 - 65536 = 10240 ∧ 65536 / ldsBytes 128 128 = 0 ∧
      128^2 = 4*64^2 := by decide

private theorem rank_card {k r : ℕ} (hr : r ≤ k) : (headRanks k r).card = r := by
  have eq : (headRanks k r).image Fin.val = range r := by
    ext n
    simp only [mem_image, headRanks, mem_filter, mem_univ, true_and, mem_range]
    exact ⟨fun ⟨i,hi,he⟩ => he ▸ hi, fun hn => ⟨⟨n,hn.trans_le hr⟩,hn,rfl⟩⟩
  simpa [card_image_of_injective _ Fin.val_injective] using congrArg Finset.card eq

/-- With ten equal positive weights and equal radii every proper prefix fails a
sub-one-slot budget under either norm-only policy. Nine is attainable at equality. -/
theorem flat_ten_forces_full_prefix {d : ℕ} (B ε : ℝ) (hB : 0 < B)
    (hε : 0 ≤ ε) (budget : ε < B/10) (u : Output d) (hu : ‖u‖ = 1) :
    let w := fun _ : Fin 10 => (1/10 : ℝ)
    let b := fun _ : Fin 10 => B
    ∀ r, 1 ≤ r → r ≤ 10 →
      let H := headRanks 10 r
      prefixPrice false w b r = (10-r : ℝ)*B/10 ∧
      ‖mixture Hᶜ w (fun _ => B • u)‖ = (10-r : ℝ)*B/10 ∧
      (∀ policy, prefixPrice policy w b r ≤ ε ↔ r = 10) ∧
      prefixPrice false w b 9 = B/10 := by
  intro w b r hr hr' H
  have W : ∑ i ∈ H, w i = (r : ℝ)/10 := by simp [H, w, rank_card hr', div_eq_mul_inv]
  have kept : envelope H w b = (r : ℝ)*B/10 := by
    simp [envelope, H, w, b, rank_card hr']; ring
  have total : envelope univ w b = B := by norm_num [envelope, w, b]; ring
  have formula (p) : prefixPrice p w b r = B - r*B/10 +
      (if p then (1-r/10)/(r/10)*(r*B/10) else 0) := by
    change gatePrice p _ (∑ i ∈ H, w i) (envelope H w b) = _
    rw [gatePrice, total, kept, W]
  have tail : (∑ i ∈ Hᶜ, w i) = (10-r : ℝ)/10 := by
    have sum := sum_add_sum_compl H w
    rw [W] at sum
    rw [show ∑ i, w i = 1 by norm_num [w]] at sum
    linarith
  refine ⟨by rw [formula]; simp; ring, ?_, fun p => ?_, ?_⟩
  · rw [aligned_norm _ _ _ (by intro i; norm_num [w]) (fun _ _ => hB.le) u hu]
    unfold envelope
    rw [← sum_mul, tail]
    ring
  · rw [formula]
    have lo : (0 : ℝ) ≤ r := by positivity
    have hi : (r : ℝ) ≤ 10 := by exact_mod_cast hr'
    have extra : 0 ≤ (1-(r : ℝ)/10)/(r/10)*(r*B/10) :=
      mul_nonneg (div_nonneg (by linarith) (by positivity)) (by positivity)
    constructor
    · intro pass
      by_contra ne
      have h9 : r ≤ 9 := by omega
      have nine : (r : ℝ) ≤ 9 := by exact_mod_cast h9
      cases p <;> simp only [Bool.false_eq_true, ite_false, ite_true, add_zero] at pass <;>
        nlinarith [mul_nonneg (sub_nonneg.mpr nine) hB.le]
    · rintro rfl
      cases p <;> norm_num <;> linarith
  · unfold prefixPrice gatePrice envelope
    simp [w, b, rank_card (by decide : 9 ≤ 10)]
    ring

end Counterexamples

end MLResearch.PrefillMoEPruningAndSparseGDN

