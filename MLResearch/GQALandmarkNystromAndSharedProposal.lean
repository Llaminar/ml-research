/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Matrix.Mul

/-!
# Landmark corrections, logit perturbations, and shared proposals for GQA

All output certificates concern a finite attention row and scalar values. The
landmark certificate accepts signed approximations. The logit bound concerns
positive exponential weights and is attained on two tokens.
-/

namespace MLResearch.GQALandmarkNystromAndSharedProposal

open Finset Matrix

noncomputable section

variable {ι : Type*}

/-- The normalized value sum for a finite row with weights `w`. -/
def weightedMean (U : Finset ι) (w v : ι → ℝ) : ℝ :=
  (∑ j ∈ U, w j * v j) / ∑ j ∈ U, w j

/-! ## N1. Landmark weights with heavy-token corrections -/

/-- Replace the landmark weight by the exact weight on each heavy token. -/
def wHyb [DecidableEq ι] (H : Finset ι) (w wTilde : ι → ℝ) (j : ι) : ℝ :=
  if j ∈ H then w j else wTilde j

/-- The hybrid sum is the landmark sum plus the exact corrections on the heavy set.
Taking the multiplier to be one gives the corresponding partition-function identity. -/
theorem nystrom_heavy_correction_sum [DecidableEq ι] (U H : Finset ι) (hH : H ⊆ U)
    (w wTilde v : ι → ℝ) :
    ∑ j ∈ U, wHyb H w wTilde j * v j =
      (∑ j ∈ U, wTilde j * v j) + ∑ j ∈ H, (w j - wTilde j) * v j := by
  rw [← sum_sdiff hH (f := fun j => wHyb H w wTilde j * v j),
    ← sum_sdiff hH (f := fun j => wTilde j * v j)]
  have tail := sum_congr (s₁ := U \ H) rfl (fun j hj =>
    show wHyb H w wTilde j * v j = wTilde j * v j by
      simp [wHyb, (mem_sdiff.mp hj).2])
  rw [tail, add_assoc, ← sum_add_distrib]
  exact congrArg _ (sum_congr rfl fun j hj => by simp [wHyb, hj]; ring)

/-- A power-function residual on the tail certifies a positive true normalizer and
an output error bound, even when individual landmark weights are negative. -/
theorem nystrom_heavy_output_bound [DecidableEq ι] (U H : Finset ι) (hH : H ⊆ U)
    (w wTilde pt v : ι → ℝ) (pq vMax : ℝ) (_hw : ∀ j ∈ U, 0 ≤ w j)
    (hres : ∀ j ∈ U \ H, |w j - wTilde j| ≤ pq * pt j)
    (hvMax : 0 ≤ vMax) (hv : ∀ j ∈ U, |v j| ≤ vMax) :
    let E := pq * ((∑ j ∈ U, pt j) - ∑ j ∈ H, pt j)
    let zHat := ∑ j ∈ U, wHyb H w wTilde j
    let yHat := weightedMean U (wHyb H w wTilde) v
    E < zHat → 0 < ∑ j ∈ U, w j ∧
      |weightedMean U w v - yHat| ≤ (vMax + |yHat|) * E / (zHat - E) := by
  intro E zHat yHat hgap
  let u := wHyb H w wTilde
  let Z := ∑ j ∈ U, w j
  let δ := fun j => w j - u j
  have hmass : ∑ j ∈ U, |δ j| ≤ E := by
    rw [← sum_sdiff hH (f := fun j => |δ j|)]
    have hz : ∑ j ∈ H, |δ j| = 0 := sum_eq_zero fun j hj => by simp [δ, u, wHyb, hj]
    rw [hz, add_zero]
    calc
      _ ≤ ∑ j ∈ U \ H, pq * pt j := sum_le_sum fun j hj => by
        simpa [δ, u, wHyb, (mem_sdiff.mp hj).2] using hres j hj
      _ = E := by rw [← mul_sum, sum_sdiff_eq_sub hH]
  have hE : 0 ≤ E := (sum_nonneg fun j _ => abs_nonneg (δ j)).trans hmass
  have hZ : |Z - zHat| ≤ E := by
    change |(∑ j ∈ U, w j) - ∑ j ∈ U, u j| ≤ E
    rw [← sum_sub_distrib]
    exact (abs_sum_le_sum_abs ..).trans hmass
  have hlower : zHat - E ≤ Z := by linarith [(abs_le.mp hZ).1]
  have hZpos := lt_of_lt_of_le (sub_pos.mpr hgap) hlower
  have hzHat : 0 < zHat := hE.trans_lt hgap
  have hy : yHat * zHat = ∑ j ∈ U, u j * v j :=
    div_mul_cancel₀ _ hzHat.ne'
  have hcenter : ∑ j ∈ U, δ j * (v j - yHat) = (∑ j ∈ U, w j * v j) - yHat * Z := by
    simp only [δ, sub_mul, mul_sub, sum_sub_distrib, ← sum_mul]
    change _ - (∑ j ∈ U, u j * v j) - (Z * yHat - zHat * yHat) = _ - yHat * Z
    rw [← hy, mul_comm zHat yHat]
    ring
  have hnum : |(∑ j ∈ U, w j * v j) - yHat * Z| ≤ (vMax + |yHat|) * E := by
    rw [← hcenter]
    calc
      _ ≤ ∑ j ∈ U, |δ j * (v j - yHat)| := abs_sum_le_sum_abs ..
      _ ≤ ∑ j ∈ U, (vMax + |yHat|) * |δ j| := sum_le_sum fun j hj => by
        rw [abs_mul, mul_comm]
        exact mul_le_mul_of_nonneg_right
          ((abs_sub _ _).trans (add_le_add_left (hv j hj) _)) (abs_nonneg _)
      _ ≤ _ := by rw [← mul_sum]; exact mul_le_mul_of_nonneg_left hmass (by positivity)
  refine ⟨hZpos, ?_⟩
  change |(∑ j ∈ U, w j * v j) / Z - yHat| ≤ _
  rw [div_sub' hZpos.ne', abs_div, abs_of_pos hZpos, mul_comm Z yHat]
  exact (div_le_div_of_nonneg_right hnum hZpos.le).trans
    (div_le_div_of_nonneg_left (by positivity) (sub_pos.mpr hgap) hlower)

private theorem spike_mean (m : ℕ) (b : ℝ) :
    weightedMean (range (m + 1)) (fun j => if j = 0 then b else 1)
      (fun j => if j = 0 then 1 else -1) = (b - m) / (b + m) := by
  simp [weightedMean, sum_range_succ', sub_eq_neg_add, add_comm]

/-- On 262144 tokens the dense row and the one-correction row agree exactly,
while top-64 and the constant rank-one landmark err in opposite directions. -/
theorem nystrom_heavy_beats_both_baselines :
    let U := range 262144
    let w := fun j : ℕ => if j = 0 then (262143 : ℝ) else 1
    let v := fun j : ℕ => if j = 0 then (1 : ℝ) else -1
    let landmark := fun _ : ℕ => (1 : ℝ)
    weightedMean U w v = 0 ∧
      weightedMean (range 64) w v = 262080 / 262206 ∧
      (999 / 1000 : ℝ) < 262080 / 262206 ∧
      weightedMean U landmark v = -(262142 / 262144) ∧
      -(262142 / 262144 : ℝ) < -(99999 / 100000) ∧
      weightedMean U (wHyb {0} w landmark) v = 0 := by
  intro U w v landmark
  have hd := spike_mean 262143 262143
  have hs := spike_mean 63 262143
  have hl := spike_mean 262143 1
  have hh : wHyb {0} w landmark = w := by
    funext j
    by_cases hj : j = 0 <;> simp [wHyb, w, landmark, hj]
  rw [hh]
  change weightedMean (range (262143 + 1)) w v = 0 ∧ _
  norm_num only [Nat.cast_ofNat, ite_self] at hd hs hl
  exact ⟨hd.trans (by norm_num), hs.trans (by norm_num), by norm_num,
    hl.trans (by norm_num), by norm_num, hd.trans (by norm_num)⟩

/-- A heavy token of weight `3m` is corrected exactly. Two tails of size `m`
and logit spread `log 2` still give error `1/6` under a constant tail landmark. -/
theorem nystrom_narrow_tail_counterexample (m : ℕ) (hm : 0 < m) :
    let U : Finset (Option (Fin m ⊕ Fin m)) := univ
    let w : Option (Fin m ⊕ Fin m) → ℝ := Option.elim' (3 * m) (Sum.elim (fun _ => 1) (fun _ => 2))
    let v : Option (Fin m ⊕ Fin m) → ℝ := Option.elim' 0 (Sum.elim (fun _ => -1) (fun _ => 1))
    let u := wHyb {none} w (fun _ => 3 / 2)
    weightedMean U w v = 1 / 6 ∧ weightedMean U u v = 0 ∧
      |weightedMean U w v - weightedMean U u v| = 1 / 6 ∧
      ∀ i j : Fin m, Real.log (w (some (Sum.inr j))) - Real.log (w (some (Sum.inl i))) =
        Real.log 2 := by
  intro U w v u
  have hm' : (m : ℝ) ≠ 0 := by positivity
  have hd : weightedMean U w v = 1 / 6 := by
    simp [weightedMean, U, Fintype.sum_option, Fintype.sum_sum_type, w, v]
    field_simp
    nlinarith
  have hh : weightedMean U u v = 0 := by
    simp [weightedMean, U, Fintype.sum_option, Fintype.sum_sum_type, u, wHyb, w, v]
  rw [hd, hh]
  norm_num [w]

/-! ## N3. Sharp softmax perturbations and orthogonal templates -/

/-- Hyperbolic tangent in exponential coordinates. -/
def tanhR (x : ℝ) : ℝ :=
  (Real.exp x - Real.exp (-x)) / (Real.exp x + Real.exp (-x))

/-- The softmax-weighted mean on the visible tokens. -/
def softmaxMean (U : Finset ι) (z v : ι → ℝ) : ℝ := weightedMean U (Real.exp ∘ z) v

private theorem tanhR_half (γ : ℝ) :
    tanhR (γ / 2) = (Real.exp γ - 1) / (Real.exp γ + 1) := by
  have h : Real.exp γ = Real.exp (γ / 2) * Real.exp (γ / 2) := by
    rw [← Real.exp_add]
    congr 1
    ring
  rw [tanhR, Real.exp_neg, h]
  field_simp

/-- Across a split with masses `x,y`, tilting the odds by at most `s²` increases
the first fraction by at most `(s-1)/(s+1)`. The slack factors as a square. -/
private theorem split_fraction_le {s x y x' y' : ℝ} (hs : 1 ≤ s)
    (hx : 0 ≤ x) (hy : 0 ≤ y) (ht : 0 < x + y) (ht' : 0 < x' + y')
    (hup : x' ≤ s * x) (hdown : y ≤ s * y') :
    x' / (x' + y') - x / (x + y) ≤ (s - 1) / (s + 1) := by
  have hs2 : 1 ≤ s ^ 2 := by nlinarith [sq_nonneg (s - 1)]
  have hb : 0 < s ^ 2 * x + y := by nlinarith [mul_nonneg (sub_nonneg.mpr hs2) hx]
  have hcross : x' * y ≤ s ^ 2 * x * y' := calc
    _ ≤ (s * x) * y := mul_le_mul_of_nonneg_right hup hy
    _ ≤ (s * x) * (s * y') := mul_le_mul_of_nonneg_left hdown (by positivity)
    _ = _ := by ring
  calc
    _ ≤ (s ^ 2 * x) / (s ^ 2 * x + y) - x / (x + y) := by
      apply sub_le_sub_right
      apply (div_le_div_iff₀ ht' hb).2
      linarith only [hcross]
    _ ≤ _ := by
      rw [div_sub_div _ _ hb.ne' ht.ne', div_le_div_iff₀ (mul_pos hb ht) (by linarith)]
      nlinarith only [mul_nonneg (sub_nonneg.mpr hs) (sq_nonneg (s * x - y))]

private theorem unit_softmax_shift_le (U : Finset ι) (hU : U.Nonempty)
    (z z' f : ι → ℝ) (γ : ℝ) (hγ : 0 ≤ γ)
    (hz : ∀ i ∈ U, |z' i - z i| ≤ γ) (hf : ∀ i ∈ U, 0 ≤ f i ∧ f i ≤ 1) :
    softmaxMean U z' f - softmaxMean U z f ≤ tanhR (γ / 2) := by
  let mass (t g : ι → ℝ) := ∑ i ∈ U, Real.exp (t i) * g i
  let g := fun i => 1 - f i
  have hg (i) (hi : i ∈ U) : 0 ≤ g i := sub_nonneg.mpr (hf i hi).2
  have total (t : ι → ℝ) : mass t f + mass t g = ∑ i ∈ U, Real.exp (t i) := by
    dsimp [mass, g]
    rw [← sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  have pos (t : ι → ℝ) : 0 < mass t f + mass t g := by
    rw [total]
    exact sum_pos (fun i _ => Real.exp_pos (t i)) hU
  have mean (t : ι → ℝ) : softmaxMean U t f = mass t f / (mass t f + mass t g) := by
    rw [total]
    rfl
  have tilt (t t' k : ι → ℝ) (hk : ∀ i ∈ U, 0 ≤ k i)
      (h : ∀ i ∈ U, t' i ≤ γ + t i) : mass t' k ≤ Real.exp γ * mass t k := by
    dsimp [mass]
    rw [mul_sum]
    apply sum_le_sum
    intro i hi
    rw [← mul_assoc, ← Real.exp_add]
    exact mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr (h i hi)) (hk i hi)
  rw [mean, mean, tanhR_half]
  apply split_fraction_le (Real.one_le_exp hγ)
  · exact sum_nonneg fun i hi => mul_nonneg (Real.exp_pos _).le (hf i hi).1
  · exact sum_nonneg fun i hi => mul_nonneg (Real.exp_pos _).le (hg i hi)
  · exact pos z
  · exact pos z'
  · exact tilt z z' f (fun i hi => (hf i hi).1) fun i hi => by linarith [(abs_le.mp (hz i hi)).2]
  · exact tilt z' z g hg fun i hi => by linarith [(abs_le.mp (hz i hi)).1]

/-- A uniform logit error of at most `γ` changes a softmax mean over a value
interval of diameter `D` by at most `D * tanhR (γ / 2)`. -/
theorem softmax_log_perturbation_tanh (U : Finset ι) (hU : U.Nonempty)
    (z z' v : ι → ℝ) (a D γ : ℝ) (hD : 0 ≤ D) (hγ : 0 ≤ γ)
    (hz : ∀ i ∈ U, |z' i - z i| ≤ γ) (hv : ∀ i ∈ U, a ≤ v i ∧ v i ≤ a + D) :
    |softmaxMean U z' v - softmaxMean U z v| ≤ D * tanhR (γ / 2) := by
  let f := fun i => (v i - a) / D
  have hf (i) (hi : i ∈ U) : 0 ≤ f i ∧ f i ≤ 1 := by
    refine ⟨div_nonneg (sub_nonneg.mpr (hv i hi).1) hD, ?_⟩
    exact div_le_of_le_mul₀ hD zero_le_one (by linarith [(hv i hi).2])
  have hvf (i) (hi : i ∈ U) : v i = a + D * f i := by
    rcases hD.eq_or_lt with h | h
    · rw [← h, zero_mul, add_zero]
      linarith [(hv i hi).1, (hv i hi).2]
    · dsimp [f]
      field_simp
      ring
  have affine (t : ι → ℝ) : softmaxMean U t v = a + D * softmaxMean U t f := by
    have hZ := sum_pos (fun i (_ : i ∈ U) => Real.exp_pos (t i)) hU
    simp only [softmaxMean, weightedMean, Function.comp_apply]
    apply (div_eq_iff hZ.ne').2
    calc
      _ = ∑ i ∈ U, (a * Real.exp (t i) + D * (Real.exp (t i) * f i)) :=
        sum_congr rfl fun i hi => by rw [hvf i hi]; ring
      _ = _ := by
        rw [sum_add_distrib, ← mul_sum, ← mul_sum]
        field_simp
  have hab : |softmaxMean U z' f - softmaxMean U z f| ≤ tanhR (γ / 2) := by
    apply abs_le.mpr
    constructor
    · have h := unit_softmax_shift_le U hU z' z f γ hγ
                  (fun i hi => (abs_sub_comm (z i) (z' i)).trans_le (hz i hi)) hf
      linarith
    · exact unit_softmax_shift_le U hU z z' f γ hγ hz hf
  rw [affine z', affine z, add_sub_add_left_eq_sub, ← mul_sub, abs_mul, abs_of_nonneg hD]
  exact mul_le_mul_of_nonneg_left hab hD

/-- Two logits exchanging `-γ/2` and `γ/2`, with values `D,0`, attain the bound. -/
theorem softmax_log_perturbation_tanh_attained (γ D : ℝ) (hγ : 0 ≤ γ) (hD : 0 ≤ D) :
    let z : Fin 2 → ℝ := ![-(γ / 2), γ / 2]
    let z' : Fin 2 → ℝ := ![γ / 2, -(γ / 2)]
    let v : Fin 2 → ℝ := ![D, 0]
    (∀ i, |z' i - z i| = γ) ∧
      |softmaxMean univ z' v - softmaxMean univ z v| = D * tanhR (γ / 2) := by
  intro z z' v
  constructor
  · intro i
    fin_cases i
    · change |γ / 2 - -(γ / 2)| = γ
      rw [show γ / 2 - -(γ / 2) = γ by ring, abs_of_nonneg hγ]
    · change |-(γ / 2) - γ / 2| = γ
      rw [show -(γ / 2) - γ / 2 = -γ by ring, abs_neg, abs_of_nonneg hγ]
  · have h : Real.exp (-(γ / 2)) ≤ Real.exp (γ / 2) := Real.exp_le_exp.mpr (by linarith)
    have ht : 0 ≤ tanhR (γ / 2) := div_nonneg (sub_nonneg.mpr h) (by positivity)
    suffices he : softmaxMean univ z' v - softmaxMean univ z v = D * tanhR (γ / 2) by
      rw [he, abs_of_nonneg (mul_nonneg hD ht)]
    simp [softmaxMean, weightedMean, Fin.sum_univ_two, z, z', v, tanhR, add_comm]
    ring

/-- Squared Euclidean norm in coordinates. -/
def normSq {d : ℕ} (x : Fin d → ℝ) : ℝ := ∑ i, x i ^ 2

/-- An orthogonal RoPE transform preserves dots, so query and key template residuals
bound the rotated logit error by two Euclidean Cauchy–Schwarz terms. -/
theorem rope_template_error_le {d : ℕ} (R : Matrix (Fin d) (Fin d) ℝ) (hR : Rᵀ * R = 1)
    (q k qBar kBar : Fin d → ℝ) :
    |dotProduct (R *ᵥ q) (R *ᵥ k) - dotProduct (R *ᵥ qBar) (R *ᵥ kBar)| ≤
      Real.sqrt (normSq (q - qBar)) * Real.sqrt (normSq k) +
      Real.sqrt (normSq qBar) * Real.sqrt (normSq (k - kBar)) := by
  have rot (x y : Fin d → ℝ) : dotProduct (R *ᵥ x) (R *ᵥ y) = dotProduct x y := by
    rw [← Matrix.dotProduct_transpose_mulVec, Matrix.mulVec_mulVec, hR, Matrix.one_mulVec,
      dotProduct_comm y x]
  have cs (x y : Fin d → ℝ) :
      |dotProduct x y| ≤ Real.sqrt (normSq x) * Real.sqrt (normSq y) := by
    calc
      _ ≤ ∑ i, |x i * y i| := abs_sum_le_sum_abs ..
      _ = ∑ i, |x i| * |y i| := sum_congr rfl fun _ _ => abs_mul ..
      _ ≤ _ := by simpa [normSq] using Real.sum_mul_le_sqrt_mul_sqrt univ
                    (fun i => |x i|) (fun i => |y i|)
  have split : dotProduct q k - dotProduct qBar kBar =
      dotProduct (q - qBar) k + dotProduct qBar (k - kBar) := by
    rw [sub_dotProduct, dotProduct_sub]
    ring
  rw [rot, rot, split]
  exact (abs_add_le ..).trans (add_le_add (cs _ _) (cs _ _))

/-! ## N4. Optimal shared proposals and exact rejection sampling -/

/-- Euclidean length of the vector of head envelopes for token `j`. -/
def sharedScore {H n : ℕ} (ratio : Fin H → Fin n → ℝ) (j : Fin n) : ℝ :=
  Real.sqrt (∑ h, (ratio h j) ^ 2)

/-- Normalize the shared scores to obtain one proposal for all query heads. -/
def optPi {H n : ℕ} (ratio : Fin H → Fin n → ℝ) (j : Fin n) : ℝ :=
  sharedScore ratio j / ∑ t, sharedScore ratio t

/-- The ShorResearch Cauchy–Schwarz bound on the sum of the per-head second moments is attained
by the normalized shared scores. This applies in particular to a group of twelve heads. -/
theorem shared_gqa_proposal_optimal {H n : ℕ} (ratio : Fin H → Fin n → ℝ)
    (hr : ∀ h j, 0 < ratio h j) (htot : 0 < ∑ j, sharedScore ratio j)
    (π : Fin n → ℝ) (hπ : ∀ j, 0 < π j) (hnorm : ∑ j, π j = 1) :
    (∑ j, sharedScore ratio j) ^ 2 ≤ ∑ h, ∑ j, (ratio h j) ^ 2 / π j ∧
      (∀ j, 0 < optPi ratio j) ∧ (∑ j, optPi ratio j) = 1 ∧
      (∑ h, ∑ j, (ratio h j) ^ 2 / optPi ratio j) = (∑ j, sharedScore ratio j) ^ 2 := by
  have hH : H ≠ 0 := by
    rintro rfl
    simp [sharedScore] at htot
  let h₀ : Fin H := ⟨0, Nat.pos_of_ne_zero hH⟩
  have hpos (j) : 0 < sharedScore ratio j := Real.sqrt_pos.2
    (sum_pos' (fun h _ => sq_nonneg (ratio h j)) ⟨h₀, mem_univ _, sq_pos_of_pos (hr h₀ j)⟩)
  have regroup (q : Fin n → ℝ) : (∑ h, ∑ j, (ratio h j) ^ 2 / q j) =
      ∑ j, (sharedScore ratio j) ^ 2 / q j := by
    rw [sum_comm]
    apply sum_congr rfl
    intro j _
    rw [← sum_div, sharedScore, Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)]
  rw [regroup, regroup]
  refine ⟨?_, fun j => div_pos (hpos j) htot, ?_, ?_⟩
  · simpa [hnorm] using sq_sum_div_le_sum_sq_div univ (sharedScore ratio) (fun j _ => hπ j)
  · simp only [optPi, ← sum_div, div_self htot.ne']
  · calc
      _ = ∑ j, sharedScore ratio j * (∑ t, sharedScore ratio t) := by
        apply sum_congr rfl
        intro j _
        rw [optPi]
        field_simp [(hpos j).ne']
      _ = _ := by rw [← sum_mul, sq]

/-- Proposing proportionally to the envelopes and accepting with probability `w/U`
gives the exact normalized weight law. The reciprocal acceptance probability gives
the mean waiting time for repeated independent proposals. -/
theorem rejection_softmax_exact_unbiased (T : Finset ι) (w U v : ι → ℝ)
    (hw : ∀ j ∈ T, 0 < w j) (henv : ∀ j ∈ T, w j ≤ U j)
    (hU : 0 < ∑ j ∈ T, U j) (hZ : 0 < ∑ j ∈ T, w j) :
    let uTot := ∑ j ∈ T, U j
    let Z := ∑ j ∈ T, w j
    let π := fun j => U j / uTot
    let pAccept := ∑ j ∈ T, π j * (w j / U j)
    pAccept = Z / uTot ∧ 0 < pAccept ∧ pAccept ≤ 1 ∧ 1 / pAccept = uTot / Z ∧
      (∀ j ∈ T, π j * (w j / U j) / pAccept = w j / Z) ∧
      (∑ j ∈ T, (π j * (w j / U j) / pAccept) * v j) = weightedMean T w v := by
  intro uTot Z π pAccept
  have atom (j) (hj : j ∈ T) : π j * (w j / U j) = w j / uTot := by
    have hu := (hw j hj).trans_le (henv j hj)
    dsimp [π]
    field_simp
  have ha : pAccept = Z / uTot := (sum_congr rfl atom).trans (sum_div ..).symm
  have cond (j) (hj : j ∈ T) : π j * (w j / U j) / pAccept = w j / Z := by
    rw [ha, atom j hj]
    field_simp [show uTot ≠ 0 from hU.ne']
  refine ⟨ha, ha ▸ div_pos hZ hU, ?_, by rw [ha, one_div_div], cond, ?_⟩
  · rw [ha, div_le_one hU]
    exact sum_le_sum henv
  · unfold weightedMean
    rw [sum_div]
    apply sum_congr rfl
    intro j hj
    rw [cond j hj]
    ring

/-- Mean squared error about zero for the mean of `S` independent uniform token draws.
Every ordered tuple occurs with probability `1 / n^S`. -/
def uniformRowMSE {n : ℕ} (S : ℕ) (v : Fin n → ℝ) : ℝ :=
  (∑ x : Fin S → Fin n, ((∑ i, v (x i)) / S) ^ 2) / (n : ℝ) ^ S

/-- Sum the shifted second moment over the product sample space by exposing its first draw. -/
private theorem tuple_second_moment {n : ℕ} (v : Fin n → ℝ)
    (hmean : ∑ j, v j = 0) (hsq : ∑ j, v j ^ 2 = n) (S : ℕ) (c : ℝ) :
    (∑ x : Fin S → Fin n, (c + ∑ i, v (x i)) ^ 2) = (n : ℝ) ^ S * (c ^ 2 + S) := by
  induction S generalizing c with
  | zero => simp
  | succ S ih =>
    rw [← (Fin.consEquiv (fun _ : Fin (S + 1) => Fin n)).sum_comp,
      Fintype.sum_prod_type]
    simp only [Fin.consEquiv_apply, Fin.sum_univ_succ, Fin.cons_zero, Fin.cons_succ,
      ← add_assoc, ih, ← mul_sum]
    rw [pow_succ (n : ℝ) S]
    simp only [add_sq, sum_add_distrib, ← mul_sum, hmean, hsq, mul_zero, add_zero,
      sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, Nat.cast_succ]
    ring

/-- A balanced uniform row with values `±1` has one-draw variance one. Enumerating
the independent tuples gives MSE `1/S` and the exact sample threshold for RMS `10⁻⁴`. -/
theorem flat_row_balanced_sample_variance {n : ℕ} (hn : 0 < n) (v : Fin n → ℝ)
    (hsign : ∀ j, v j = -1 ∨ v j = 1) (hmean : ∑ j, v j = 0) (S : ℕ) (hS : 0 < S) :
    weightedMean univ (fun _ => 1) v = 0 ∧ (∑ j, v j ^ 2) / n = 1 ∧
      uniformRowMSE S v = 1 / S ∧
      (Real.sqrt (uniformRowMSE S v) ≤ 1 / 10000 ↔ 100000000 ≤ S) := by
  have hn' : (n : ℝ) ≠ 0 := by positivity
  have hS' : 0 < (S : ℝ) := by positivity
  have hsq : ∑ j, v j ^ 2 = n := by
    calc
      _ = ∑ _j : Fin n, (1 : ℝ) := sum_congr rfl fun j _ => by
        rcases hsign j with hj | hj <;> norm_num [hj]
      _ = _ := by simp
  have mse : uniformRowMSE S v = 1 / S := by
    have hm := tuple_second_moment v hmean hsq S 0
    simp only [zero_add, zero_pow (by decide : 2 ≠ 0)] at hm
    simp only [uniformRowMSE, div_pow, ← sum_div, hm]
    field_simp
  refine ⟨by simp [weightedMean, hmean], by rw [hsq, div_self hn'], mse, ?_⟩
  rw [mse, Real.sqrt_le_iff, and_iff_right (by norm_num : (0 : ℝ) ≤ 1 / 10000),
    div_le_iff₀ hS']
  constructor
  · intro h
    exact_mod_cast (show (100000000 : ℝ) ≤ S by linarith)
  · intro h
    have h' : (100000000 : ℝ) ≤ S := by exact_mod_cast h
    linarith

/-! ## N5. Random Maclaurin features on orthogonal axes -/

/-- A scaled coordinate vector supported at axis `a`. -/
def scaledAxis {d : ℕ} (a : Fin d) (L : ℝ) (i : Fin d) : ℝ := if i = a then L else 0

/-- On distinct coordinate axes every degree-`p` Random Maclaurin feature has
squared value `L^(4p)`, pointwise in the signs. At scale two and degree thirteen
this exceeds `4.5 × 10^15` despite the zero true dot product. -/
theorem random_maclaurin_variance_explosion {d : ℕ} (a b : Fin d) (hab : a ≠ b)
    (L : ℝ) (p : ℕ) :
    let x := scaledAxis a L
    let k := scaledAxis b L
    dotProduct x k = 0 ∧
      (∀ σ : Fin d → ℝ, (∀ i, σ i ^ 2 = 1) →
        (dotProduct σ x * dotProduct σ k) ^ 2 = L ^ 4) ∧
      (∀ σ : Fin p → Fin d → ℝ, (∀ r i, σ r i ^ 2 = 1) →
        (∏ r, (dotProduct (σ r) x * dotProduct (σ r) k)) ^ 2 = L ^ (4 * p)) ∧
      (2 : ℝ) ^ (4 * 13) = 2 ^ 52 ∧ (4500000000000000 : ℝ) < 2 ^ 52 := by
  intro x k
  have axis (f : Fin d → ℝ) (t : Fin d) : dotProduct f (scaledAxis t L) = f t * L := by
    simp [dotProduct, scaledAxis, mul_ite]
  have term (σ : Fin d → ℝ) (hσ : ∀ i, σ i ^ 2 = 1) :
      (dotProduct σ x * dotProduct σ k) ^ 2 = L ^ 4 := by
    change (dotProduct σ (scaledAxis a L) * dotProduct σ (scaledAxis b L)) ^ 2 = _
    rw [axis, axis]
    simp only [mul_pow, hσ, one_mul]
    ring
  refine ⟨?_, term, ?_, by norm_num, by norm_num⟩
  · change dotProduct (scaledAxis a L) (scaledAxis b L) = 0
    simp [axis, scaledAxis, hab.symm]
  · intro σ hσ
    rw [← prod_pow]
    simp only [term _ (hσ _), prod_const, card_univ, Fintype.card_fin, pow_mul]

end

end MLResearch.GQALandmarkNystromAndSharedProposal
