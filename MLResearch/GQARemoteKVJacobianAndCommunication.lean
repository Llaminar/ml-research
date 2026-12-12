/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.FDeriv.Analytic
import Mathlib.Analysis.Analytic.Uniqueness
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Normed.Module.FiniteDimension
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Topology.Baire.CompleteMetrizable

/-!
# Remote key and value identification in softmax GQA

All probes below use the effective query q / √a. Message counts charge each
point-to-point receipt once. The grid results concern a local alphabet.
-/

namespace MLResearch.GQARemoteKVJacobianAndCommunication

noncomputable section

open Filter Topology Matrix

variable {a c n t : ℕ} {J : Type} [Fintype J]

/-- A block of prepared keys and values, with the coordinate maximum norm. -/
abbrev KV (J : Type) (a c : ℕ) := J → (Fin a → ℝ) × (Fin c → ℝ)

/-- The effective query includes the attention temperature. -/
def effective (q : Fin a → ℝ) := (Real.sqrt a)⁻¹ • q

/-- A single unnormalized softmax weight. -/
def mass (u : Fin a → ℝ) (x : KV J a c) (j : J) := Real.exp (u ⬝ᵥ (x j).1)

/-- The extra denominator and numerator are the known local KV contributions. -/
def row (u : Fin a → ℝ) (d : ℝ) (b : Fin c → ℝ) (x : KV J a c) (i : Fin c) :=
  (b i + ∑ j, mass u x j * (x j).2 i) / (d + ∑ j, mass u x j)

/-- Ordinary scaled dot-product attention on the visible records. -/
def attention (q : Fin a → ℝ) : KV J a c → Fin c → ℝ := row (effective q) 0 0

/-- Normalized softmax probability on the visible records. -/
def probability (q : Fin a → ℝ) (x : KV J a c) (j : J) :=
  mass (effective q) x j / ∑ k, mass (effective q) x k

private def scoreL (u : Fin a → ℝ) (j : J) : KV J a c →L[ℝ] ℝ :=
  LinearMap.toContinuousLinearMap {
    toFun x := u ⬝ᵥ (x j).1
    map_add' _ _ := dotProduct_add _ _ _
    map_smul' _ _ := dotProduct_smul _ _ _ }

private def valL (j : J) (i : Fin c) : KV J a c →L[ℝ] ℝ :=
  LinearMap.toContinuousLinearMap {
    toFun x := (x j).2 i
    map_add' _ _ := rfl
    map_smul' _ _ := rfl }

private theorem quotient {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {f g : E → ℝ} {L M : E →L[ℝ] ℝ} {x : E}
    (hf : HasFDerivAt f L x) (hg : HasFDerivAt g M x) (h : g x ≠ 0) :
    HasFDerivAt (fun y => f y / g y)
      (f x • (-(g x ^ 2)⁻¹ • M) + (g x)⁻¹ • L) x := by
  simp only [div_eq_mul_inv]
  exact hf.fun_mul ((hasDerivAt_inv h).comp_hasFDerivAt x hg)

private theorem row_calc (u : Fin a → ℝ) (d : ℝ) (b : Fin c → ℝ) (x : KV J a c)
    (h : d + ∑ j, mass u x j ≠ 0) :
    DifferentiableAt ℝ (row u d b) x ∧
      ∀ (v : KV J a c) (i : Fin c), fderiv ℝ (row u d b) x v i =
        ∑ j, mass u x j / (d + ∑ k, mass u x k) *
          ((v j).2 i + (u ⬝ᵥ (v j).1) * ((x j).2 i - row u d b x i)) := by
  have hm (j : J) : HasFDerivAt (fun y => mass u y j)
      (mass u x j • scoreL u j) x := (scoreL u j).hasFDerivAt.exp
  have hd := (HasFDerivAt.fun_sum (u := Finset.univ) fun j _ => hm j).const_add d
  have hn (i : Fin c) := (HasFDerivAt.fun_sum (u := Finset.univ)
    fun j _ => (hm j).fun_mul (valL j i).hasFDerivAt).const_add (b i)
  have H := hasFDerivAt_pi.mpr fun i => quotient (hn i) hd h
  refine ⟨H.differentiableAt, fun v i => ?_⟩
  rw [show fderiv ℝ (row u d b) x = _ from H.fderiv]
  simp only [ContinuousLinearMap.pi_apply, _root_.add_apply,
    _root_.smul_apply, _root_.sum_apply, smul_eq_mul]
  change (b i + ∑ j, mass u x j * (x j).2 i) *
      (-((d + ∑ j, mass u x j) ^ 2)⁻¹ * ∑ j, mass u x j * (u ⬝ᵥ (v j).1)) +
      (d + ∑ j, mass u x j)⁻¹ * (∑ j, (mass u x j * (v j).2 i +
        (x j).2 i * (mass u x j * (u ⬝ᵥ (v j).1)))) = _
  rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro j _
  unfold row
  simp only [div_eq_mul_inv, ← inv_pow]
  ring

private theorem pos_mass [Nonempty J] (u : Fin a → ℝ) (x : KV J a c) :
    0 < ∑ j, mass u x j :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty

section Partial

variable [DecidableEq J]

/-- Insert a perturbation at a single visible record. -/
def slot (j : J) : ((Fin a → ℝ) × (Fin c → ℝ)) →L[ℝ] KV J a c :=
  LinearMap.toContinuousLinearMap {
    toFun v := Pi.single j v
    map_add' _ _ := Pi.single_add _ _ _
    map_smul' _ _ := Pi.single_smul' _ _ _ }

private theorem partial_calc (q : Fin a → ℝ) (x : KV J a c) (j : J)
    {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (L : E →L[ℝ] ((Fin a → ℝ) × (Fin c → ℝ))) (M : E →L[ℝ] (Fin c → ℝ))
    (h : ∀ v i, probability q x j * ((L v).2 i +
      (effective q ⬝ᵥ (L v).1) * ((x j).2 i - attention q x i)) = M v i) :
    HasFDerivAt (fun v => attention q (x + slot j (L v))) M 0 := by
  let : Nonempty J := ⟨j⟩
  obtain ⟨hd, hv⟩ := row_calc (effective q) 0 0 x (by simpa using (pos_mass _ x).ne')
  let R := (slot j).comp L
  have hd' : HasFDerivAt (attention q) (fderiv ℝ (attention q) x) (x + R 0) := by
    rw [map_zero, add_zero]
    exact hd.hasFDerivAt
  refine (hd'.comp 0 (R.hasFDerivAt.const_add x)).congr_fderiv ?_
  ext v i
  rw [ContinuousLinearMap.comp_apply, attention, hv, Finset.sum_eq_single j]
  · simpa [R, slot, probability, attention] using h v i
  · intro k _ hk
    simp [R, slot, Pi.single_eq_of_ne hk]
  · simp

/-- Value partial in increment coordinates, exactly the probability times the identity. -/
theorem softmax_value_derivative (q : Fin a → ℝ) (x : KV J a c) (j : J) :
    HasFDerivAt (fun v => attention q (x + slot j (0, v)))
      (probability q x j • ContinuousLinearMap.id ℝ (Fin c → ℝ)) 0 := by
  apply partial_calc q x j (ContinuousLinearMap.inr ℝ _ _)
  intros
  simp

/-- One output lane of the same value partial. -/
theorem softmax_value_coordinate (q : Fin a → ℝ) (x : KV J a c) (j : J) (i : Fin c) :
    HasFDerivAt (fun v => attention q (x + slot j (0, v)) i)
      (probability q x j • (ContinuousLinearMap.proj i : (Fin c → ℝ) →L[ℝ] ℝ)) 0 := by
  exact (hasFDerivAt_pi'.mp (softmax_value_derivative q x j) i).congr_fderiv (by ext; rfl)

/-- Dot product as a linear functional. -/
def probe (q : Fin a → ℝ) : (Fin a → ℝ) →L[ℝ] ℝ :=
  LinearMap.toContinuousLinearMap {
    toFun v := q ⬝ᵥ v
    map_add' _ _ := dotProduct_add _ _ _
    map_smul' _ _ := dotProduct_smul _ _ _ }

/-- Key partial in increment coordinates, a centered outer product. -/
theorem softmax_key_derivative (q : Fin a → ℝ) (x : KV J a c) (j : J) :
    HasFDerivAt (fun v => attention q (x + slot j (v, 0)))
      ((probability q x j / Real.sqrt a) •
        (probe q).smulRight ((x j).2 - attention q x)) 0 := by
  apply partial_calc q x j (ContinuousLinearMap.inl ℝ _ _)
  intro v i
  simp [probe, effective, smul_dotProduct, div_eq_mul_inv]
  ring

end Partial

/-- Subtract the mean including the zero anchor. -/
def centered (J : Type) [Fintype J] [DecidableEq J] : Matrix J J ℝ :=
  1 - ((Fintype.card J : ℝ) + 1)⁻¹ • Matrix.of (fun _ _ => (1 : ℝ))

/-- The explicit inverse adds the all-ones matrix. -/
theorem anchor_centered_basis_independent (J : Type) [Fintype J] [DecidableEq J] :
    centered J * (1 + Matrix.of (fun _ _ => (1 : ℝ))) = 1 ∧
    IsUnit (centered J).det ∧ LinearIndependent ℝ (centered J).col := by
  let A : Matrix J J ℝ := Matrix.of fun _ _ => 1
  have h : centered J * (1 + A) = 1 := by
    rw [centered, sub_mul, one_mul, Matrix.smul_mul, Matrix.mul_add, mul_one]
    ext i j
    simp [A, Matrix.mul_apply]
    field_simp
    ring
  have hu := isUnit_iff_ne_zero.mpr (Matrix.det_ne_zero_of_right_inverse h)
  exact ⟨h, hu, Matrix.linearIndependent_cols_of_isUnit
    ((Matrix.isUnit_iff_isUnit_det _).mpr hu)⟩

/-- Centered basis vectors in any injective placement of the group's lanes. -/
def coeff (lane : J ↪ Fin c) (j : J) (i : Fin c) : ℝ :=
  (Pi.single (lane j) 1 : Fin c → ℝ) i -
    (∑ k, (Pi.single (lane k) 1 : Fin c → ℝ) i) / ((Fintype.card J : ℝ) + 1)

private theorem coeff_independent (lane : J ↪ Fin c) : LinearIndependent ℝ (coeff lane) := by
  classical
  let L : (Fin c → ℝ) →ₗ[ℝ] (J → ℝ) :=
    { toFun f := fun i => f (lane i)
      map_add' _ _ := rfl
      map_smul' _ _ := rfl }
  apply LinearIndependent.of_comp L
  have e : L ∘ coeff lane = (centered J).col := by
    ext j i
    simp [L, coeff, Pi.single_apply, centered, Matrix.one_apply, Matrix.col]
  rw [e]
  exact (anchor_centered_basis_independent J).2.2

/-- The anchor probe block separates all key perturbations, hence has rank a times |J|. -/
theorem anchor_probe_kronecker_rank (lane : J ↪ Fin c)
    (U : Fin a → Fin a → ℝ) (hu : LinearIndependent ℝ U) :
    Function.Injective (fun v : J → Fin a → ℝ => fun r i =>
      ∑ j, ((U r ⬝ᵥ v j) / ((Fintype.card J : ℝ) + 1)) * coeff lane j i) := by
  intro v w h
  have hi : Function.Injective (Matrix.of U).mulVec :=
    Matrix.mulVec_injective_iff_isUnit.mpr (Matrix.linearIndependent_rows_iff_isUnit.mp hu)
  funext j
  apply hi
  funext r
  have hz : ∑ k, ((U r ⬝ᵥ v k) / ((Fintype.card J : ℝ) + 1) -
      (U r ⬝ᵥ w k) / ((Fintype.card J : ℝ) + 1)) • coeff lane k = 0 := by
    ext i
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, sub_mul,
      Finset.sum_sub_distrib, Pi.zero_apply]
    exact sub_eq_zero.mpr (congrFun (congrFun h r) i)
  exact (div_left_inj' (by positivity : (Fintype.card J : ℝ) + 1 ≠ 0)).mp
    (sub_eq_zero.mp (Fintype.linearIndependent_iff.mp (coeff_independent lane) _ hz j))

section Geometry

variable (ha : 2 ≤ a)

private def axis (ha : 2 ≤ a) : Fin a := ⟨1, ha⟩

private def first (ha : 2 ≤ a) : Fin a := ⟨0, Nat.lt_of_lt_of_le (by decide : 0 < 2) ha⟩

/-- Rational unit-circle chart on the first two key coordinates. -/
def circle (ha : 2 ≤ a) (x : ℝ) : Fin a → ℝ :=
  (Pi.single (first ha) ((1 - x^2) / (1 + x^2)) : Fin a → ℝ) +
  (Pi.single (axis ha) (2*x / (1 + x^2)) : Fin a → ℝ)

private theorem circle_dot (u : Fin a → ℝ) (x : ℝ) :
    u ⬝ᵥ circle ha x =
      u (first ha) * ((1 - x^2) / (1 + x^2)) + u (axis ha) * (2*x / (1 + x^2)) := by
  rw [circle, dotProduct_add, dotProduct_single, dotProduct_single]

/-- The exact logit gap is quadratic in the chart separation. -/
theorem circle_gap (x y : ℝ) :
    1 - circle ha x ⬝ᵥ circle ha y = 2*(x-y)^2 / ((1+x^2)*(1+y^2)) := by
  have h : first ha ≠ axis ha := fun e => by
    have := congrArg Fin.val e
    simp [first, axis] at this
  rw [circle_dot]
  simp [circle, Pi.single_eq_of_ne h, Pi.single_eq_of_ne h.symm]
  field_simp
  ring

private theorem circle_cont : Continuous (circle ha) := by
  apply continuous_pi
  intro i
  simp only [circle, Pi.add_apply, Pi.single_apply]
  split_ifs <;> fun_prop (disch := intro; positivity)

private def center (h : Fin t) : ℝ := (h.val : ℝ) + 1

private theorem center_inj : Function.Injective (center (t := t)) := by
  intro i j hij
  exact Fin.ext (by simpa [center] using hij)

/-- An ordered probe frame in the strict normal cone of a group. -/
def Frame (ha : 2 ≤ a) (h : Fin t) (U : Fin a → Fin a → ℝ) : Prop :=
  LinearIndependent ℝ U ∧ ∀ r, 0 < U r ⬝ᵥ circle ha (center h) ∧
    ∀ k, k ≠ h → U r ⬝ᵥ circle ha (center k) < U r ⬝ᵥ circle ha (center h)

private theorem frame_independent (z : Fin a → ℝ) (i : Fin a) (hz : z i ≠ 0)
    (ε : ℝ) (he : ε ≠ 0) :
    LinearIndependent ℝ (fun r => if r = i then z else z + Pi.single r ε) := by
  let U : Matrix (Fin a) (Fin a) ℝ :=
    Matrix.of (fun r => if r = i then z else z + Pi.single r ε)
  suffices Function.Injective U.mulVec from
    Matrix.linearIndependent_rows_iff_isUnit.mpr (Matrix.mulVec_injective_iff_isUnit.mp this)
  intro v w hv
  have eq (r : Fin a) : (if r = i then z else z + Pi.single r ε) ⬝ᵥ v =
      (if r = i then z else z + Pi.single r ε) ⬝ᵥ w := congrFun hv r
  have hi : z ⬝ᵥ v = z ⬝ᵥ w := by simpa using eq i
  have rest (r : Fin a) (hr : r ≠ i) : v r = w r := by
    have hh := eq r
    simp only [hr, ↓reduceIte, add_dotProduct, single_dotProduct, hi] at hh
    exact mul_left_cancel₀ he (add_left_cancel hh)
  funext r
  by_cases hr : r = i
  · subst r
    have hz' := sub_eq_zero.mpr hi
    rw [← dotProduct_sub, dotProduct, Finset.sum_eq_single i] at hz'
    · exact sub_eq_zero.mp ((mul_eq_zero.mp hz').resolve_left hz)
    · intro k _ hk
      simp [rest k hk]
    · simp
  · exact rest r hr

/-- One center direction and small independent tilts select the same group. -/
theorem probe_frame_exists (h : Fin t) : ∃ U, Frame ha h U := by
  let z := circle ha (center h)
  let U (ε : ℝ) (r : Fin a) := if r = axis ha then z else z + Pi.single r ε
  have cz (r : Fin a) (k : Fin t) :
      Tendsto (fun ε => U ε r ⬝ᵥ circle ha (center k)) (𝓝[>] (0 : ℝ))
        (𝓝 (z ⬝ᵥ circle ha (center k))) := by
    by_cases hr : r = axis ha
    · simp [U, hr]
    · simp only [U, hr, ↓reduceIte, add_dotProduct, single_dotProduct]
      have hε : Tendsto (fun e : ℝ => e) (𝓝[>] 0) (𝓝 0) := tendsto_id.mono_left nhdsWithin_le_nhds
      simpa using (hε.mul_const (circle ha (center k) r)).const_add (z ⬝ᵥ circle ha (center k))
  have one : z ⬝ᵥ circle ha (center h) = 1 := by
    have := circle_gap ha (center h) (center h)
    simp [z] at this ⊢
    linarith
  have ev : ∀ᶠ ε in 𝓝[>] (0 : ℝ), ∀ r, 0 < U ε r ⬝ᵥ circle ha (center h) ∧
      ∀ k, k ≠ h → U ε r ⬝ᵥ circle ha (center k) < U ε r ⬝ᵥ circle ha (center h) := by
    refine eventually_all.mpr fun r => ((cz r h).eventually
      (lt_mem_nhds (by rw [one]; exact zero_lt_one))).and (eventually_all.mpr fun k => ?_)
    by_cases hk : k = h
    · exact Eventually.of_forall fun _ hne => (hne hk).elim
    have gap := circle_gap ha (center h) (center k)
    have hne := sub_ne_zero.mpr (center_inj.ne (Ne.symm hk))
    have hp : 0 < 1 - z ⬝ᵥ circle ha (center k) := by unfold z; rw [gap]; positivity
    exact ((cz r k).eventually_lt (cz r h) (by rw [one]; linarith)).mono fun _ e _ => e
  obtain ⟨ε, hε, he⟩ := ((show ∀ᶠ ε in 𝓝[>] (0 : ℝ), 0 < ε from self_mem_nhdsWithin).and ev).exists
  refine ⟨U ε, frame_independent z (axis ha) ?_ ε (ne_of_gt hε), he⟩
  have hn : axis ha ≠ first ha := by simp [axis, first]
  simp [z, circle, Pi.single_eq_of_ne hn, center]
  constructor <;> positivity

private def drift (x d T : ℝ) := x + d / T^2

private theorem drift_lim (x d : ℝ) : Tendsto (drift x d) atTop (𝓝 x) := by
  unfold drift
  simpa using ((tendsto_pow_atTop (by decide : 2 ≠ 0)).const_div_atTop d).const_add x

private theorem gap_growth (x y d e : ℝ) (h : x ≠ y ∨ d ≠ e) :
    Tendsto (fun T => T^5 *
      (1 - circle ha (drift x d T) ⬝ᵥ circle ha (drift y e T))) atTop atTop := by
  simp only [circle_gap]
  have hl := drift_lim x d
  have hr := drift_lim y e
  have hd := ((hl.pow 2).const_add 1).mul ((hr.pow 2).const_add 1)
  by_cases hxy : x = y
  · subst y
    have hde := sub_ne_zero.mpr (h.resolve_left (not_not.mpr rfl))
    have hk := (tendsto_const_nhds (x := 2*(d-e)^2)).div hd (by positivity)
    refine (tendsto_id.atTop_mul_pos (by positivity) hk).congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with T ht
    simp only [id, Pi.div_apply, drift]
    field_simp
    ring
  · exact (tendsto_pow_atTop (by decide : 5 ≠ 0)).atTop_mul_pos
      (by have := sub_ne_zero.mpr hxy; positivity)
      ((((hl.sub hr).pow 2).const_mul 2).div hd (by positivity))

private theorem suppressed (f : ℝ → ℝ) (hf : Tendsto f atTop atTop) :
    Tendsto (fun T => T^6 * Real.exp (-(T * f T))) atTop (𝓝 0) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (Real.tendsto_pow_mul_exp_neg_atTop_nhds_zero 6) ?_ ?_
  · exact Eventually.of_forall fun T => by positivity
  · filter_upwards [eventually_gt_atTop (0 : ℝ), hf.eventually (eventually_ge_atTop 1)]
      with T ht h
    gcongr
    exact le_mul_of_one_le_right ht.le h

private theorem drift_score (u : Fin a → ℝ) (x d : ℝ) :
    Tendsto (fun T => T * (u ⬝ᵥ circle ha (drift x d T) - u ⬝ᵥ circle ha x)) atTop (𝓝 0) := by
  by_cases hd : d = 0
  · simp [hd, drift]
  let f (z : ℝ) := u ⬝ᵥ circle ha z
  have hf : DifferentiableAt ℝ f x := by
    simp only [f, circle_dot]
    fun_prop (disch := positivity)
  have hh : Tendsto (fun T : ℝ => d / T^2) atTop (𝓝[≠] 0) := by
    refine tendsto_nhdsWithin_iff.mpr ⟨(tendsto_pow_atTop (by decide)).const_div_atTop d, ?_⟩
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with T ht
    exact div_ne_zero hd (by positivity)
  have h := (tendsto_id.const_div_atTop d).mul (hf.hasDerivAt.tendsto_slope_zero.comp hh)
  rw [zero_mul] at h
  refine h.congr' ?_
  filter_upwards [eventually_gt_atTop (0 : ℝ)] with T ht
  simp only [id, Function.comp_apply, smul_eq_mul, f, drift]
  field_simp

private theorem off_score (u : Fin a → ℝ) (x d b : ℝ) (hb : u ⬝ᵥ circle ha x < b) :
    Tendsto (fun T => Real.exp (T * (u ⬝ᵥ circle ha (drift x d T) - b))) atTop (𝓝 0) := by
  have h : Tendsto (fun T => u ⬝ᵥ circle ha (drift x d T)) atTop (𝓝 (u ⬝ᵥ circle ha x)) :=
    (probe u).continuous.continuousAt.tendsto.comp
      ((circle_cont ha).continuousAt.tendsto.comp (drift_lim x d))
  refine (Real.tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp
    (tendsto_id.atTop_mul_pos (sub_pos.mpr hb) (tendsto_const_nhds.sub h)))).congr ?_
  intro T
  simp [← mul_neg]

end Geometry

section Probes

variable (ha : 2 ≤ a) (g : Fin n → Fin t) (lane : Fin n → Fin c)

private def delta (j : Fin n) : ℝ := j.val + (1 : ℝ)

/-- Remote keys drift by T⁻² in the chart. Values mark lanes within each group. -/
def sample (ha : 2 ≤ a) (g : Fin n → Fin t) (lane : Fin n → Fin c) (T : ℝ) :
    KV (Fin n) a c := fun j =>
  (circle ha (drift (center (g j)) (delta j) T), Pi.single (lane j) 1)

/-- One zero-valued anchor per group and m additional visible zero records. -/
def anchors (ha : 2 ≤ a) (t m : ℕ) (u : Fin a → ℝ) :=
  (∑ h : Fin t, Real.exp (u ⬝ᵥ circle ha (center h))) + m

private theorem anchor_pos [NeZero t] (m : ℕ) (u : Fin a → ℝ) : 0 < anchors ha t m u :=
  add_pos_of_pos_of_nonneg (Finset.sum_pos (fun _ _ => Real.exp_pos _)
    Finset.univ_nonempty) (by positivity)

private def basisVal (lane : Fin n → Fin c) (j : Fin n) (i : Fin c) :=
  (Pi.single (lane j) 1 : Fin c → ℝ) i

private def mean (lane : Fin n → Fin c) (w : Fin n → ℝ) (d : ℝ) (i : Fin c) :=
  (∑ j, w j * basisVal lane j i) / (d + ∑ j, w j)

private theorem normalized [NeZero t] (m : ℕ) (u : Fin a → ℝ) (T b : ℝ)
    (w : Fin n → ℝ) (d : ℝ)
    (hw : ∀ j, w j = Real.exp (u ⬝ᵥ (sample ha g lane T j).1 - b))
    (hd : d = anchors ha t m u / Real.exp b) (v : KV (Fin n) a c) (i : Fin c) :
    fderiv ℝ (row u (anchors ha t m u) 0) (sample ha g lane T) v i =
    ∑ j, w j / (d + ∑ k, w k) * ((v j).2 i +
      (u ⬝ᵥ (v j).1) * (basisVal lane j i - mean lane w d i)) := by
  let x := sample ha g lane T
  have he : ∀ j, w j = mass u x j / Real.exp b := fun j => by
    rw [hw, Real.exp_sub]; rfl
  have hp : anchors ha t m u + ∑ j, mass u x j ≠ 0 :=
    (add_pos_of_pos_of_nonneg (anchor_pos ha m u)
      (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)).ne'
  have hZ : d + ∑ k, w k = (anchors ha t m u + ∑ k, mass u x k) / Real.exp b := by
    simp only [hd, he, ← Finset.sum_div, add_div]
  have hm : mean lane w d i = row u (anchors ha t m u) 0 x i := by
    rw [mean, hZ]
    simp only [he, div_mul_eq_mul_div, ← Finset.sum_div, row, Pi.zero_apply, zero_add,
      div_div_div_cancel_right₀ (Real.exp_pos b).ne']
    rfl
  rw [(row_calc _ _ _ _ hp).2]
  simp only [hm, hZ]
  simp only [he, div_div_div_cancel_right₀ (Real.exp_pos b).ne']
  rfl

/-- Individual retrieval probe in effective coordinates. -/
def fast (ha : 2 ≤ a) (g : Fin n → Fin t) (j : Fin n) (T : ℝ) :=
  T^6 • circle ha (drift (center (g j)) (delta j) T)

private def fastW (ha : 2 ≤ a) (g : Fin n → Fin t) (j : Fin n) (T : ℝ) (k : Fin n) :=
  Real.exp (fast ha g j T ⬝ᵥ circle ha (drift (center (g k)) (delta k) T) - T^6)

private theorem fast_decay (j : Fin n) (x e : ℝ) (h : delta j ≠ e) :
    Tendsto (fun T => T^6 * Real.exp
      (fast ha g j T ⬝ᵥ circle ha (drift x e T) - T^6)) atTop (𝓝 0) := by
  refine (suppressed _ (gap_growth ha (center (g j)) x (delta j) e (.inr h))).congr ?_
  intro T
  simp only [fast, smul_dotProduct, smul_eq_mul]
  ring_nf

private theorem fast_local (j : Fin n) (m : ℕ) :
    Tendsto (fun T => T^6 * (anchors ha t m (fast ha g j T) / Real.exp (T^6)))
      atTop (𝓝 0) := by
  have hs := tendsto_finsetSum (Finset.univ : Finset (Fin t)) fun k _ =>
    fast_decay ha g j (center k) 0 (by unfold delta; positivity)
  have he := (suppressed _ (tendsto_pow_atTop (by decide : 5 ≠ 0))).mul_const (m : ℝ)
  simp only [Finset.sum_const_zero, zero_mul] at hs he
  have hh := hs.add he
  rw [add_zero] at hh
  refine hh.congr fun T => ?_
  simp only [anchors, add_div, Finset.sum_div, mul_add, Finset.mul_sum, Real.exp_sub,
    Real.exp_neg, show ∀ x, drift x 0 T = x by simp [drift], show T * T^5 = T^6 by ring]
  ring

private theorem remove_pow {w : ℝ → ℝ}
    (h : Tendsto (fun T => T^6 * w T) atTop (𝓝 0)) : Tendsto w atTop (𝓝 0) := by
  have hh := h.mul (tendsto_inv_atTop_zero.comp (tendsto_pow_atTop (by decide : 6 ≠ 0)))
  rw [zero_mul] at hh
  refine hh.congr' ?_
  filter_upwards [eventually_gt_atTop (0 : ℝ)] with T ht
  simp only [Function.comp_apply]
  field_simp

private theorem fast_weight (j k : Fin n) :
    Tendsto (fun T => fastW ha g j T k) atTop (𝓝 (if k = j then 1 else 0)) := by
  by_cases hk : k = j
  · subst k
    have h (x : ℝ) : circle ha x ⬝ᵥ circle ha x = 1 := by
      have := circle_gap ha x x
      simp at this
      linarith
    simp [fastW, fast, smul_dotProduct, h]
  · rw [ite_eq_right hk]
    exact remove_pow (fast_decay ha g j _ _ (by simp [delta]; exact fun e => hk (Fin.ext e.symm)))

private theorem mean_lim {w : ℝ → Fin n → ℝ} {d : ℝ → ℝ} {p : Fin n → ℝ} {b : ℝ}
    (hw : ∀ j, Tendsto (fun T => w T j) atTop (𝓝 (p j)))
    (hd : Tendsto d atTop (𝓝 b)) (hp : b + ∑ j, p j ≠ 0) (i : Fin c) :
    Tendsto (fun T => mean lane (w T) (d T) i) atTop (𝓝 (mean lane p b i)) :=
  (tendsto_finsetSum _ fun j _ => (hw j).mul_const _).div
    (hd.add (tendsto_finsetSum _ fun j _ => hw j)) hp

private theorem fast_err (j : Fin n) (i : Fin c)
    {d : ℝ → ℝ} (hd : Tendsto (fun T => T^6 * d T) atTop (𝓝 0))
    (hz : Tendsto (fun T => d T + ∑ k, fastW ha g j T k) atTop (𝓝 1)) :
    Tendsto (fun T => T^6 * (basisVal lane j i - mean lane (fastW ha g j T) (d T) i))
      atTop (𝓝 0) := by
  have hk (k : Fin n) : Tendsto (fun T => T^6 * fastW ha g j T k *
      (basisVal lane j i - basisVal lane k i)) atTop (𝓝 0) := by
    by_cases h : k = j
    · simp [h]
    · have he : delta j ≠ delta k := by simp [delta]; exact fun e => h (Fin.ext e.symm)
      simpa only [zero_mul] using! (fast_decay ha g j (center (g k)) _ he).mul_const
        (basisVal lane j i - basisVal lane k i)
  have hh := ((hd.mul_const (basisVal lane j i)).add
    (tendsto_finsetSum Finset.univ fun k _ => hk k)).div hz one_ne_zero
  simp only [zero_mul, Finset.sum_const_zero, add_zero, div_one] at hh
  refine hh.congr' ?_
  filter_upwards [hz.eventually (lt_mem_nhds zero_lt_one)] with T h
  simp only [Pi.div_apply, mean, mul_assoc, ← Finset.mul_sum, mul_sub, Finset.sum_sub_distrib,
    ← Finset.sum_mul]
  field_simp
  ring

/-- The unscaled retrieval rows converge on every perturbation to [I, 0] in V,K order. -/
theorem retrieval_probe_limit [NeZero t] (j : Fin n) (m : ℕ) (v : KV (Fin n) a c)
    (i : Fin c) :
    Tendsto (fun T => fderiv ℝ (row (fast ha g j T) (anchors ha t m (fast ha g j T)) 0)
      (sample ha g lane T) v i) atTop (𝓝 ((v j).2 i)) := by
  let d (T : ℝ) := anchors ha t m (fast ha g j T) / Real.exp (T^6)
  let w := fastW ha g j
  let p (k : Fin n) : ℝ := if k = j then 1 else 0
  have hd : Tendsto (fun T => T^6 * d T) atTop (𝓝 0) := fast_local ha g j m
  have hw : ∀ k, Tendsto (fun T => w T k) atTop (𝓝 (p k)) := fast_weight ha g j
  have hz : Tendsto (fun T => d T + ∑ k, w T k) atTop (𝓝 1) := by
    simpa [p] using (remove_pow hd).add (tendsto_finsetSum Finset.univ fun k _ => hw k)
  have key (k : Fin n) : Tendsto (fun T => w T k * T^6 *
      (basisVal lane k i - mean lane (w T) (d T) i)) atTop (𝓝 0) := by
    by_cases hk : k = j
    · subst k
      simpa only [mul_assoc, mul_zero] using (hw j).mul (fast_err ha g lane j i hd hz)
    · have he : delta j ≠ delta k := by simp [delta]; exact fun e => hk (Fin.ext e.symm)
      have hm := mean_lim lane hw (remove_pow hd) (by simp [p]) i
      simpa only [zero_mul, mul_comm (w _ k)] using!
        (fast_decay ha g j (center (g k)) _ he).mul
          ((tendsto_const_nhds (x := basisVal lane k i)).sub hm)
  have term (k : Fin n) : Tendsto (fun T => w T k / (d T + ∑ l, w T l) *
      ((v k).2 i + (fast ha g j T ⬝ᵥ (v k).1) * (basisVal lane k i - mean lane (w T) (d T) i)))
      atTop (𝓝 (p k * (v k).2 i)) := by
    have hc := (circle_cont ha).continuousAt.tendsto.comp (drift_lim (center (g j)) (delta j))
    have hu := (probe (v k).1).continuous.continuousAt.tendsto.comp hc
    have ht := (((hw k).mul_const ((v k).2 i)).add ((key k).mul hu)).div hz one_ne_zero
    rw [zero_mul, add_zero, div_one] at ht
    refine ht.congr fun T => ?_
    simp only [fast, Pi.div_apply, smul_dotProduct, smul_eq_mul, Function.comp_apply]
    rw [show ∀ z, probe (v k).1 z = z ⬝ᵥ (v k).1 from fun z => dotProduct_comm (v k).1 z]
    ring
  have hs := tendsto_finsetSum Finset.univ fun k _ => term k
  simp only [p, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ,
    ↓reduceIte] at hs
  exact hs.congr fun T => (normalized ha g lane m _ T (T^6) (w T) (d T)
    (fun _ => rfl) rfl v i).symm

private theorem slow_weight (h k : Fin t) (d : ℝ) (u : Fin a → ℝ)
    (hu : ∀ l, l ≠ h → u ⬝ᵥ circle ha (center l) < u ⬝ᵥ circle ha (center h)) :
    Tendsto (fun T => Real.exp ((T • u) ⬝ᵥ circle ha (drift (center k) d T) -
      T * (u ⬝ᵥ circle ha (center h)))) atTop (𝓝 (if k = h then 1 else 0)) := by
  simp only [smul_dotProduct, smul_eq_mul, ← mul_sub]
  by_cases hk : k = h
  · subst k
    simpa using (drift_score ha u (center h) d).rexp
  · rw [ite_eq_right hk]
    exact off_score ha _ _ _ _ (hu k hk)

private theorem slow_local (h : Fin t) (m : ℕ) (u : Fin a → ℝ)
    (hp : 0 < u ⬝ᵥ circle ha (center h))
    (hu : ∀ l, l ≠ h → u ⬝ᵥ circle ha (center l) < u ⬝ᵥ circle ha (center h)) :
    Tendsto (fun T : ℝ => anchors ha t m (T • u) /
      Real.exp (T * (u ⬝ᵥ circle ha (center h)))) atTop (𝓝 1) := by
  have hs := tendsto_finsetSum Finset.univ fun k _ => slow_weight ha h k 0 u hu
  have hm := (Real.tendsto_exp_atTop.comp
    (tendsto_id.atTop_mul_pos hp tendsto_const_nhds)).const_div_atTop (m : ℝ)
  simpa [anchors, drift, add_div, Finset.sum_div, Real.exp_sub, Function.comp_def] using hs.add hm

private def select (g : Fin n → Fin t) (h : Fin t) (k : Fin n) : ℝ :=
  if g k = h then 1 else 0

private theorem fiber_sum (h : Fin t) (f : Fin n → ℝ) :
    ∑ j, select g h j * f j = ∑ j : {j // g j = h}, f j := by
  simp only [select, ite_mul, one_mul, zero_mul, ← Finset.sum_filter]
  exact Finset.sum_subtype _ (by simp) _

private theorem fiber_size (h : Fin t) :
    1 + ∑ j, select g h j = (Fintype.card {j // g j = h} : ℝ) + 1 := by
  simpa [add_comm] using congrArg (fun x : ℝ => x + 1) (fiber_sum g h fun _ => 1)

/-- The nonzero block of the limiting group Jacobian. -/
def block (g : Fin n → Fin t) (lane : Fin n → Fin c) (h : Fin t)
    (u : Fin a → ℝ) (v : KV (Fin n) a c) (i : Fin c) :=
  ∑ j, select g h j / (1 + ∑ k, select g h k) *
    ((u ⬝ᵥ (v j).1) * (basisVal lane j i - mean lane (select g h) 1 i))

/-- After division by T, the value part vanishes and only the selected group's keys remain. -/
theorem cluster_probe_limit [NeZero t] (h : Fin t) (m : ℕ) (U : Fin a → Fin a → ℝ)
    (hu : Frame ha h U) (r : Fin a) (v : KV (Fin n) a c) (i : Fin c) :
    Tendsto (fun T : ℝ => T⁻¹ * fderiv ℝ
      (row (T • U r) (anchors ha t m (T • U r)) 0) (sample ha g lane T) v i)
      atTop (𝓝 (block g lane h (U r) v i)) := by
  let u := U r
  let b (T : ℝ) := T * (u ⬝ᵥ circle ha (center h))
  let w (T : ℝ) (j : Fin n) :=
    Real.exp ((T • u) ⬝ᵥ (sample ha g lane T j).1 - b T)
  let d (T : ℝ) := anchors ha t m (T • u) / Real.exp (b T)
  have hw (j) : Tendsto (fun T => w T j) atTop (𝓝 (select g h j)) :=
    slow_weight ha h (g j) (delta j) _ (hu.2 r).2
  have hd : Tendsto d atTop (𝓝 1) := slow_local ha h m u (hu.2 r).1 (hu.2 r).2
  have hn : 1 + ∑ k, select g h k ≠ 0 := by rw [fiber_size]; positivity
  have hz := hd.add (tendsto_finsetSum Finset.univ fun j _ => hw j)
  have hm := mean_lim lane hw hd hn i
  have term (j : Fin n) := ((hw j).div hz hn).mul
    ((tendsto_inv_atTop_zero.mul_const ((v j).2 i)).add
      (((tendsto_const_nhds (x := basisVal lane j i)).sub hm).const_mul (u ⬝ᵥ (v j).1)))
  have hs := tendsto_finsetSum Finset.univ fun j _ => term j
  simp only [zero_mul, zero_add] at hs
  refine hs.congr' ?_
  filter_upwards [eventually_gt_atTop (0 : ℝ)] with T ht
  rw [normalized ha g lane m (T • u) T (b T) (w T) (d T) (fun _ => rfl) rfl,
    Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  simp only [Pi.div_apply, smul_dotProduct, smul_eq_mul, u]
  field_simp

private theorem block_eq (h : Fin t) (e : {j // g j = h} ↪ Fin c)
    (he : ∀ j, e j = lane j) (u : Fin a → ℝ) (v : KV (Fin n) a c) (i : Fin c) :
    block g lane h u v i = ∑ j : {j // g j = h},
      ((u ⬝ᵥ (v j).1) / ((Fintype.card {j // g j = h} : ℝ) + 1)) * coeff e j i := by
  simp only [block, mean, fiber_size, fiber_sum, coeff, he, basisVal]
  erw [← fiber_sum g h (fun j => ((u ⬝ᵥ (v j).1) / ((Fintype.card {j // g j = h} : ℝ) + 1)) *
    (basisVal lane j i - (∑ k : {j // g j = h}, basisVal lane k i) /
      ((Fintype.card {j // g j = h} : ℝ) + 1)))]
  apply Finset.sum_congr rfl
  intro j _
  simp only [basisVal]
  ring

end Probes

section Stability

variable {E F : Type} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F] [FiniteDimensional ℝ F]

/-- Pointwise convergence suffices for stability of full column rank in finite dimension. -/
private theorem eventually_injective (A : ℝ → E →L[ℝ] F) (L : E → F)
    (hl : ∀ v, Tendsto (fun T => A T v) atTop (𝓝 (L v))) (hi : Function.Injective L) :
    ∀ᶠ T in atTop, Function.Injective (A T) := by
  let b := Module.finBasis ℝ E
  let B : (Fin (Module.finrank ℝ E) → F) →ₗ[ℝ] E →L[ℝ] F :=
    LinearMap.toContinuousLinearMap.toLinearMap.comp (b.constr ℝ).toLinearMap
  have eq (M : E →L[ℝ] F) : B (M ∘ b) = M := by
    apply LinearMap.toContinuousLinearMap.symm.injective
    apply b.ext
    intro i
    exact b.constr_basis ℝ (M ∘ b) i
  have h := B.continuous_of_finiteDimensional.continuousAt.tendsto.comp
    (tendsto_pi_nhds.mpr (fun i => hl (b i)))
  change Tendsto (fun T => B (A T ∘ b)) atTop (𝓝 (B (L ∘ b))) at h
  simp only [eq] at h
  have e : ⇑(B (L ∘ b)) = L := by
    funext v
    exact tendsto_nhds_unique (((ContinuousLinearMap.apply ℝ F v).continuous.tendsto _).comp h) (hl v)
  refine h.eventually (p := fun M : E →L[ℝ] F => Function.Injective ⇑M) ?_
  apply ContinuousLinearMap.isOpen_injective.mem_nhds
  change Function.Injective ⇑(B (L ∘ b))
  rwa [e]

end Stability

/-- Minimal number of groups (for positive c). -/
def groups (n c : ℕ) := (n + c - 1) / c

/-- The ceiling test used by both CP layouts. -/
private theorem groups_le (hc : 0 < c) : groups n c ≤ t ↔ n ≤ t * c := by
  rw [groups, Nat.div_le_iff_le_mul hc]
  omega

/-- One retrieval per remote record and a full probe frame per anchor. -/
abbrev Rows (n t a : ℕ) := Fin n ⊕ Fin t × Fin a

/-- Output rows including any additional visible local zero records. -/
def receiver (ha : 2 ≤ a) (m : Rows n t a → ℕ) (u : Rows n t a → Fin a → ℝ)
    (x : KV (Fin n) a c) (r : Rows n t a) :=
  row (u r) (anchors ha t (m r) (u r)) 0 x

private theorem limit_inj (e : Fin n ↪ Fin t × Fin c) (U : Fin t → Fin a → Fin a → ℝ)
    (hu : ∀ h, LinearIndependent ℝ (U h)) :
    Function.Injective (fun v : KV (Fin n) a c => Sum.elim (fun j => (v j).2)
      (fun p : Fin t × Fin a => block (fun j => (e j).1) (fun j => (e j).2)
        p.1 (U p.1 p.2) v)) := by
  intro v w hv
  let g (j) := (e j).1
  let lane (j) := (e j).2
  funext j
  refine Prod.ext ?_ (congrFun hv (.inl j))
  let l : {k // g k = g j} ↪ Fin c :=
    ⟨fun k => lane k, fun k k' hk => Subtype.ext
      (e.injective (Prod.ext (k.property.trans k'.property.symm) hk))⟩
  have key : (fun k : {k // g k = g j} => (v k).1) = fun k : {k // g k = g j} => (w k).1 := by
    apply anchor_probe_kronecker_rank l _ (hu (g j))
    funext r i
    have E : block g lane (g j) (U (g j) r) v i =
        block g lane (g j) (U (g j) r) w i := congrFun (congrFun hv (.inr (g j, r))) i
    rwa [block_eq g lane (g j) l (fun _ => rfl), block_eq g lane (g j) l (fun _ => rfl)] at E
  exact congrFun key ⟨j, rfl⟩

private theorem receiver_diff [NeZero t] (ha : 2 ≤ a) (m : Rows n t a → ℕ)
    (u : Rows n t a → Fin a → ℝ) (x : KV (Fin n) a c) (r : Rows n t a) :
    DifferentiableAt ℝ (row (u r) (anchors ha t (m r) (u r)) 0) x :=
  (row_calc _ _ _ _ (add_pos_of_pos_of_nonneg (anchor_pos ha _ _)
    (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)).ne').1

private theorem rank_witness [NeZero t] (ha : 2 ≤ a) (m : Rows n t a → ℕ)
    (e : Fin n ↪ Fin t × Fin c) (U : Fin t → Fin a → Fin a → ℝ)
    (hu : ∀ h, Frame ha h (U h)) :
    let g := fun j => (e j).1
    let lane := fun j => (e j).2
    let u := fun T : ℝ => Sum.elim (fun j => fast ha g j T)
      (fun p : Fin t × Fin a => T • U p.1 p.2)
    ∀ᶠ T in atTop, Function.Injective
      (fderiv ℝ (receiver ha m (u T)) (sample ha g lane T)) := by
  intro g lane u
  let x := sample ha g lane
  let s (T : ℝ) : Rows n t a → ℝ := Sum.elim (fun _ => 1) (fun _ => T⁻¹)
  let A (T : ℝ) := ContinuousLinearMap.pi fun r =>
    s T r • fderiv ℝ (row (u T r) (anchors ha t (m r) (u T r)) 0) (x T)
  have hA : ∀ᶠ T in atTop, Function.Injective (A T) := by
    refine eventually_injective A _ ?_ (limit_inj e U fun h => (hu h).1)
    intro v
    apply tendsto_pi_nhds.mpr
    intro r
    apply tendsto_pi_nhds.mpr
    intro i
    cases r with
    | inl j =>
      simpa only [A, s, Sum.elim_inl, ContinuousLinearMap.pi_apply, one_smul] using!
        retrieval_probe_limit ha g lane j (m (.inl j)) v i
    | inr p => exact cluster_probe_limit ha g lane p.1 (m (.inr p)) _ (hu p.1) p.2 v i
  filter_upwards [hA] with T h
  intro v w hv
  apply h
  unfold receiver at hv
  rw [fderiv_pi (receiver_diff ha m (u T) (x T))] at hv
  funext r
  exact congrArg (fun y => s T r • y) (congrFun hv r)

/-- Real dimension of a KV block. -/
private theorem kv_dimension : Module.finrank ℝ (KV (Fin n) a c) = n * (a + c) := by
  simp [KV, Module.finrank_pi_fintype, Module.finrank_prod]

/-- Proposition 4. Any grouping capacity n ≤ tc works, including t = ⌈n/c⌉.
Extra visible local records can vary in number from row to row. -/
theorem remote_kv_full_rank [NeZero t] (ha : 2 ≤ a) (hc : n ≤ t * c)
    (m : Rows n t a → ℕ) :
    ∃ (u : Rows n t a → Fin a → ℝ) (x : KV (Fin n) a c),
      Function.Injective (fderiv ℝ (receiver ha m u) x) ∧
      Module.finrank ℝ (LinearMap.range (fderiv ℝ (receiver ha m u) x).toLinearMap) =
        n * (a + c) := by
  obtain ⟨e⟩ := Function.Embedding.nonempty_of_card_le
    (show Fintype.card (Fin n) ≤ Fintype.card (Fin t × Fin c) by simpa)
  choose U hu using probe_frame_exists ha (t := t)
  obtain ⟨T, hT⟩ := (rank_witness ha m e U hu).exists
  refine ⟨_, _, hT, ?_⟩
  exact (LinearMap.finrank_range_of_inj (f := (fderiv ℝ _ _).toLinearMap) hT).trans kv_dimension

section Communication

variable {E F : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F] {r G P b : ℕ}

/-- A fixed-length received transcript after fixing the local input.
Both maps may incorporate the entire interaction. -/
def Factors (f : E → F) (r : ℕ) : Prop :=
  ∃ (m : E → Fin r → ℝ) (read : (Fin r → ℝ) → F), Differentiable ℝ m ∧
    (∀ x, DifferentiableAt ℝ read (m x)) ∧ f = read ∘ m

/-- The chain rule bounds the output rank by the number of received scalars. -/
theorem smooth_protocol_rank_bound (f : E → F) (h : Factors f r) (x : E) :
    Module.finrank ℝ (LinearMap.range (fderiv ℝ f x).toLinearMap) ≤ r := by
  obtain ⟨m, read, hm, hd, rfl⟩ := h
  rw [((hd x).hasFDerivAt.comp x (hm x).hasFDerivAt).fderiv]
  refine (Submodule.finrank_mono (LinearMap.range_comp_le_range
    (fderiv ℝ m x).toLinearMap (fderiv ℝ read (m x)).toLinearMap)).trans ?_
  simpa using (LinearMap.finrank_range_le (fderiv ℝ read (m x)).toLinearMap)

private theorem send_input [FiniteDimensional ℝ E] (f : E → F) (hf : Differentiable ℝ f)
    (h : Module.finrank ℝ E = r) : Factors f r := by
  let L : E ≃L[ℝ] (Fin r → ℝ) := ContinuousLinearEquiv.ofFinrankEq (by simpa)
  exact ⟨L, f ∘ L.symm, L.differentiable, fun x =>
    (hf.comp L.symm.differentiable) _, by ext x; simp⟩

/-- Anchor and row budgets for the selected subproblem. -/
def Fits (a c n b rows : ℕ) : Prop :=
  groups n c ≤ b ∧ n + a * groups n c ≤ rows

/-- All requested rows with arbitrary known K and V, including a masked local suffix. -/
def outputs {I : Type} {e : ℕ} (mask : I → Finset (Fin e)) (u : I → Fin a → ℝ)
    (z : KV (Fin t ⊕ Fin e) a c) (x : KV (Fin n) a c) (r : I) :=
  row (u r)
    ((∑ j : Fin t, mass (u r) z (.inl j)) + ∑ j ∈ mask r, mass (u r) z (.inr j))
    (fun i => (∑ j : Fin t, mass (u r) z (.inl j) * (z (.inl j)).2 i) +
      ∑ j ∈ mask r, mass (u r) z (.inr j) * (z (.inr j)).2 i) x

/-- The same budget must work for all local inputs and queries. -/
def Receipts (a c n b : ℕ) {rows : ℕ}
    (mask : Fin rows → Finset (Fin (b - groups n c))) (r : ℕ) : Prop :=
  ∀ (u : Fin rows → Fin a → ℝ) (z : KV (Fin (groups n c) ⊕ Fin (b - groups n c)) a c),
    Factors (outputs (n := n) mask u z) r

private theorem positive_groups (hc : 0 < c) (hn : n ≠ 0) : NeZero (groups n c) := by
  constructor
  intro h
  have := (groups_le (n := n) (t := 0) hc).mp h.le
  simp [hn] at this

/-- The minimal subproblem embeds into any sufficient row and anchor budgets. -/
private theorem probe_capacity {rows : ℕ} (h : Fits a c n b rows) :
    Nonempty (Fin (groups n c) ↪ Fin b) ∧ Nonempty (Rows n (groups n c) a ↪ Fin rows) := by
  constructor
  · exact Function.Embedding.nonempty_of_card_le (by simpa using h.1)
  · exact Function.Embedding.nonempty_of_card_le (by simpa [Rows, mul_comm] using h.2)

private theorem restrict_rows {I K : Type} [Fintype I] [Fintype K]
    (ι : I ↪ K) {f : E → K → Fin c → ℝ} (hf : Factors f r) :
    Factors (fun x i => f x (ι i)) r := by
  obtain ⟨m, read, hm, hd, rfl⟩ := hf
  exact ⟨m, fun y i => read y (ι i), hm, fun x =>
    differentiableAt_pi.mpr fun i => differentiableAt_pi.mp (hd x) (ι i), rfl⟩

/-- Send the entire remote input for the upper bound. For the converse, extend
the critical probes to all rows and specialize the known KV block. -/
theorem receiver_optimal {rows : ℕ} (ha : 2 ≤ a) (hc : 0 < c) (h : Fits a c n b rows)
    (mask : Fin rows → Finset (Fin (b - groups n c))) :
    IsLeast {r | Receipts a c n b mask r} (n * (a + c)) := by
  constructor
  · intro u z
    apply send_input _ _ kv_dimension
    by_cases hn : n = 0
    · subst n
      exact differentiable_of_subsingleton
    let : NeZero n := ⟨hn⟩
    intro x
    apply differentiableAt_pi.mpr
    intro i
    unfold outputs
    exact (row_calc _ _ _ x (add_pos_of_nonneg_of_pos (add_nonneg
      (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)
      (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)) (pos_mass _ x)).ne').1
  · intro r hr
    by_cases hn : n = 0
    · simp [hn]
    let := positive_groups hc hn
    obtain ⟨ι⟩ := (probe_capacity h).2
    let m (i) := (mask (ι i)).card
    obtain ⟨u, x, _, hk⟩ := remote_kv_full_rank ha ((groups_le hc).mp le_rfl) m
    let z : KV (Fin (groups n c) ⊕ Fin (b - groups n c)) a c :=
      Sum.elim (fun j => (circle ha (center j), 0)) (fun _ => 0)
    have hf := restrict_rows ι (hr (Function.extend ι u 0) z)
    have eq : (fun y : KV (Fin n) a c => fun i => outputs mask (Function.extend ι u 0)
        z y (ι i)) = receiver ha m u := by
      funext y i
      simp [outputs, ι.injective.extend_apply, receiver, m, z, mass, anchors]
      rfl
    rw [eq] at hf
    exact hk.ge.trans (smooth_protocol_rank_bound _ hf x)

/-- Sum of the incoming transcript lengths, with every receipt charged once. -/
def Costs (a c b : ℕ) (missing rows : Fin P → ℕ)
    (mask : ∀ i, Fin (rows i) → Finset (Fin (b - groups (missing i) c))) : Set ℕ :=
  {z | ∃ r : Fin P → ℕ, z = ∑ i, r i ∧ ∀ i, Receipts a c (missing i) b (mask i) (r i)}

private theorem optimal_sum (ha : 2 ≤ a) (hc : 0 < c) (missing rows : Fin P → ℕ)
    (h : ∀ i, Fits a c (missing i) b (rows i))
    (mask : ∀ i, Fin (rows i) → Finset (Fin (b - groups (missing i) c))) :
    IsLeast (Costs a c b missing rows mask) (∑ i, missing i * (a + c)) := by
  refine ⟨⟨_, rfl, fun i => (receiver_optimal ha hc (h i) (mask i)).1⟩, ?_⟩
  rintro z ⟨r, rfl, hr⟩
  exact Finset.sum_le_sum fun i _ => (receiver_optimal ha hc (h i) (mask i)).2 (hr i)

/-- Equation 18 with N = P b. Each shard is delivered to P−1 peers. -/
theorem full_cp_optimal (ha : 2 ≤ a) (hc : 0 < c) (_hp : 1 ≤ P)
    (h : Fits a c ((P-1)*b) b (G*b)) :
    IsLeast (Costs a c b (fun _ : Fin P => (P-1)*b) (fun _ => G*b)
      (fun _ _ => Finset.univ)) ((P-1) * (P*b) * (a+c)) := by
  have he : (P-1) * (P*b) * (a+c) = P * ((P-1)*b*(a+c)) := by ring
  rw [he]
  simpa using optimal_sum ha hc (fun _ : Fin P => (P-1)*b) (fun _ => G*b)
    (fun _ => h) (fun _ _ => Finset.univ)

private theorem triangular (P b d : ℕ) :
    (∑ i : Fin P, i.val * b * d) = (P-1) * (P*b) * d / 2 := by
  rw [← Finset.sum_mul, ← Finset.sum_mul, Fin.sum_univ_eq_sum_range (fun x => x)]
  have h := Finset.sum_range_id_mul_two P
  have e : (P-1) * (P*b) * d = (∑ i ∈ Finset.range P, i) * b * d * 2 := by
    rw [← mul_assoc, mul_comm (P-1) P, ← h]
    ring
  rw [e, Nat.mul_div_cancel _ (by decide)]

/-- Equation 19 with N = P b. Shard s moves only to ranks strictly after s. -/
theorem causal_cp_optimal (ha : 2 ≤ a) (hc : 0 < c)
    (h : ∀ i : Fin P, Fits a c (i.val*b) b (G*(b - groups (i.val*b) c))) :
    IsLeast (Costs a c b (fun i : Fin P => i.val*b)
      (fun i => G*(b - groups (i.val*b) c))
      (fun _ j => Finset.univ.filter fun k => k.val ≤ j.val / G)) ((P-1) * (P*b) * (a+c) / 2) := by
  rw [← triangular]
  exact optimal_sum ha hc _ _ h _

/-- The equal-width simplification requires exact division of the remote count. -/
theorem equal_width_sufficient {d : ℕ} (hd : 0 < d) (hp : P-1 ≤ d)
    (hg : 2*(P-1) ≤ G) (he : d ∣ (P-1)*b) : Fits d d ((P-1)*b) b (G*b) := by
  have h := (groups_le (n := (P-1)*b) (t := (P-1)*b/d) hd).mpr
    (Nat.div_mul_cancel he).ge
  have hh := Nat.mul_le_mul_right d h
  rw [Nat.div_mul_cancel he] at hh
  constructor
  · exact (groups_le hd).mpr (by rw [mul_comm b]; exact Nat.mul_le_mul_right _ hp)
  · rw [mul_comm d]
    exact (Nat.add_le_add_left hh _).trans (by
      rw [← two_mul, ← mul_assoc]; exact Nat.mul_le_mul_right _ hg)

/-- All four QFN horizons satisfy both probe tests, including rounding at every rank. -/
theorem qfn_cp_checks (N : ℕ) (h : N ∈ [4096, 16384, 65536, 262144]) :
    4 * (N/4) = N ∧ Fits 256 256 (3*(N/4)) (N/4) (12*(N/4)) ∧
    ∀ i : Fin 4, Fits 256 256 (i.val*(N/4)) (N/4)
      (12*(N/4 - groups (i.val*(N/4)) 256)) := by
  simp at h
  rcases h with rfl | rfl | rfl | rfl <;> unfold Fits groups <;> decide

/-- One copy of the public weight matrix on each value lane. -/
def valueMap (c : ℕ) (A : Matrix (Fin G) J ℝ) :
    (Fin c → J → ℝ) →L[ℝ] (Fin c → Fin G → ℝ) :=
  LinearMap.toContinuousLinearMap (LinearMap.piMap fun _ => A.mulVecLin)

/-- Equation 12 on any fixed-weight cut, including smooth interactive transcripts. -/
theorem fixed_weight_cut (A : Matrix (Fin G) J ℝ) (h : Factors (valueMap c A) r) :
    c * A.rank ≤ r := by
  have hr := smooth_protocol_rank_bound _ h 0
  rw [(valueMap c A).hasFDerivAt.fderiv] at hr
  let L := (valueMap c A).toLinearMap
  let B : (Fin c → LinearMap.range A.mulVecLin) →ₗ[ℝ] (Fin c → Fin G → ℝ) :=
    LinearMap.piMap fun _ => (LinearMap.range A.mulVecLin).subtype
  have hb (x) : B x ∈ L.range := by
    choose v hv using fun i => (x i).property
    exact ⟨v, funext hv⟩
  have hi : Function.Injective (B.codRestrict L.range hb) := by
    intro x y he
    exact funext fun i => Subtype.ext (congrFun (congrArg Subtype.val he) i)
  have ht := LinearMap.finrank_le_finrank_of_injective hi
  rw [Module.finrank_pi_fintype] at ht
  simpa [Matrix.rank] using ht.trans hr

/-- Context-sharded decode, conditional on full row rank on each nonroot shard. -/
theorem decode_lower_bound (A : Fin (P-1) → Matrix (Fin G) J ℝ)
    (r : Fin (P-1) → ℕ) (hA : ∀ s, (A s).rank = G)
    (h : ∀ s, Factors (valueMap c (A s)) (r s)) :
    (P-1)*G*c ≤ ∑ s, r s := by
  have H := Finset.sum_le_sum (s := Finset.univ)
    (fun s _ => fixed_weight_cut (A s) (h s))
  simpa [hA, mul_comm, mul_left_comm, mul_assoc] using H

/-- Changing the reference maximum preserves each unnormalized contribution,
including the mass coordinate (take v = 1). -/
theorem online_rescale (z v m M : ℝ) :
    Real.exp (m - M) * (Real.exp (z - m) * v) = Real.exp (z - M) * v := by
  rw [← mul_assoc, ← Real.exp_add, show m - M + (z - m) = z - M by ring]

/-- Reduction at a common maximum M of partial sums relative to each local maximum. -/
def merged (score v : Fin P → J → ℝ) (m : Fin P → ℝ) (M : ℝ) :=
  ∑ s, Real.exp (m s - M) * (∑ j, Real.exp (score s j - m s) * v s j)

/-- The stable reduction returns the global softmax on each value lane. -/
theorem online_merge (score v : Fin P → J → ℝ) (m : Fin P → ℝ) (M : ℝ) :
    merged score v m M / merged score (fun _ _ => 1) m M =
      (∑ s, ∑ j, Real.exp (score s j) * v s j) / ∑ s, ∑ j, Real.exp (score s j) := by
  have eq (w : Fin P → J → ℝ) :
      merged score w m M = Real.exp (-M) * ∑ s, ∑ j, Real.exp (score s j) * w s j := by
    simp only [merged, Finset.mul_sum, online_rescale]
    apply Finset.sum_congr rfl
    intro s _
    apply Finset.sum_congr rfl
    intro j _
    rw [Real.exp_sub, Real.exp_neg, div_eq_mul_inv]
    ring
  rw [eq, eq, mul_div_mul_left _ _ (Real.exp_pos _).ne']
  simp

/-- Equation 22 counts query broadcast, then maximum, mass and c numerators. -/
theorem pass_q_cost (P G a c : ℕ) :
    (P-1)*G*a + (P-1)*G*(1+1+c) = (P-1)*G*(a+c+2) := by ring

/-- Two-byte queries and four-byte stable reduction state, with both exact ratios. -/
theorem qfn_decode :
    3*12*256 = 9216 ∧ 3*12*(256+256+2) = 18504 ∧
    3*12*(2*256+4*258) = 55584 ∧
    (514 : ℚ)/256 = 2.0078125 ∧ (258 : ℚ)/256 = 1.0078125 := by norm_num

end Communication

section Inversion

variable {E F X : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F] [NormedAddCommGroup X] [NormedSpace ℝ X]

/-- A rectangular injective reference derivative suffices for the half-margin estimate. -/
theorem lower_lipschitz (f : E → F) (L : E →L[ℝ] F) {σ : ℝ} {U : Set E}
    (hl : ∀ v, σ * ‖v‖ ≤ ‖L v‖) (hu : Convex ℝ U)
    (hd : ∀ z ∈ U, DifferentiableAt ℝ f z)
    (hb : ∀ z ∈ U, ‖fderiv ℝ f z - L‖ ≤ σ/2)
    {x y : E} (hx : x ∈ U) (hy : y ∈ U) :
    σ/2 * ‖x-y‖ ≤ ‖f x - f y‖ := by
  have h := hu.norm_image_sub_le_of_norm_hasFDerivWithin_le
    (fun z hz => ((hd z hz).hasFDerivAt.sub L.hasFDerivAt).hasFDerivWithinAt) hb hy hx
  change ‖f x - L x - (f y - L y)‖ ≤ _ at h
  rw [show f x - L x - (f y - L y) = f x - f y - L (x-y) by rw [map_sub]; abel,
    norm_sub_rev] at h
  linarith [norm_sub_norm_le (L (x-y)) (f x - f y), hl (x-y)]

omit [NormedSpace ℝ E] [NormedSpace ℝ F] in
/-- A single local decoder works for every error vector strictly inside the half-grid radius. -/
theorem local_inverse_grid_retrieval {I : Type} [Nonempty I] (grid : I → E)
    (f : E → F) (U : Set E) {h μ : ℝ} (hm : 0 < μ)
    (inside : ∀ i, grid i ∈ U) (spacing : ∀ i j, i ≠ j → h ≤ ‖grid i - grid j‖)
    (hl : ∀ x ∈ U, ∀ y ∈ U, μ * ‖x-y‖ ≤ ‖f x - f y‖) :
    ∃ decode : F → I, ∀ i y, ‖y - f (grid i)‖ < μ*h/2 → decode y = i := by
  classical
  let near (y : F) (i : I) := ‖y - f (grid i)‖ < μ*h/2
  refine ⟨fun y => if he : ∃ i, near y i then he.choose else Classical.arbitrary I, ?_⟩
  intro i y hy
  have he : ∃ j, near y j := ⟨i, hy⟩
  simp only [dite_eq_left he]
  by_contra hn
  have h1 := (mul_le_mul_of_nonneg_left (spacing _ _ hn) hm.le).trans
    (hl _ (inside _) _ (inside _))
  have h2 := norm_sub_le_norm_sub_add_norm_sub (f (grid he.choose)) y (f (grid i))
  rw [norm_sub_rev _ y] at h2
  have h3 := he.choose_spec
  unfold near at h3
  linarith

variable [FiniteDimensional ℝ E] [CompleteSpace F]

private theorem inverse_ball (f : E → F) (hf : ∀ x, AnalyticAt ℝ f x)
    (p : E) (hi : Function.Injective (fderiv ℝ f p)) :
    ∃ μ > (0 : ℝ), ∃ ε > (0 : ℝ), ∀ x ∈ Metric.ball p ε, ∀ y ∈ Metric.ball p ε,
      μ * ‖x-y‖ ≤ ‖f x - f y‖ := by
  let L := fderiv ℝ f p
  obtain ⟨K, hk, ha⟩ := L.toLinearMap.exists_antilipschitzWith (LinearMap.ker_eq_bot.mpr hi)
  have hk' := NNReal.coe_pos.mpr hk
  let σ := (K : ℝ)⁻¹
  have hσ : 0 < σ/2 := by unfold σ; positivity
  obtain ⟨ε, he, H⟩ := Metric.mem_nhds_iff.mp
    ((hf p).fderiv.continuousAt (Metric.ball_mem_nhds L hσ))
  refine ⟨σ/2, hσ, ε, he, fun x hx y hy =>
    lower_lipschitz f L ?_ (convex_ball p ε) (fun z _ => (hf z).differentiableAt) ?_ hx hy⟩
  · intro v
    exact (inv_mul_le_iff₀ hk').mpr (ZeroHomClass.bound_of_antilipschitz L.toLinearMap ha v)
  · intro z hz
    exact (show ‖fderiv ℝ f z - L‖ < σ/2 by
      simpa only [Set.mem_preimage, Metric.mem_ball, dist_eq_norm] using H hz).le

private theorem analytic_dense (d : X → ℝ) (hd : ∀ x, AnalyticAt ℝ d x)
    (p : X) (hp : d p ≠ 0) : Dense {x | d x ≠ 0} := by
  rw [dense_iff_inter_open]
  rintro V ho ⟨x, hx⟩
  by_contra h
  have eq : d =ᶠ[𝓝 x] fun _ => 0 := by
    filter_upwards [ho.mem_nhds hx] with y hy
    exact of_not_not fun hn => h ⟨y, hy, hn⟩
  have he := AnalyticOnNhd.eq_of_eventuallyEq (𝕜 := ℝ)
    (fun z _ => hd z) (fun _ _ => analyticAt_const) eq
  exact hp (congrFun he p)

/-- A nonzero minor persists on an open dense set of joint inputs.
The projection may discard all records invisible to this receiver. -/
theorem joint_rank_dense [FiniteDimensional ℝ F] (R : X →L[ℝ] E)
    (hs : Function.Surjective R) (f : E → F) (hf : ∀ x, AnalyticAt ℝ f x)
    (p : E) (hp : Function.Injective (fderiv ℝ f p)) :
    IsOpen {x | Function.Injective (fderiv ℝ f (R x))} ∧
    Dense {x | Function.Injective (fderiv ℝ f (R x))} := by
  let A := fun x => fderiv ℝ f (R x)
  have ha (x) : AnalyticAt ℝ A x := (hf _).fderiv.comp (R.analyticAt x)
  constructor
  · exact ContinuousLinearMap.isOpen_injective.preimage
      (continuous_iff_continuousAt.mpr fun x => (ha x).continuousAt)
  obtain ⟨q, rfl⟩ := hs p
  obtain ⟨L, hl⟩ := (A q).toLinearMap.exists_leftInverse_of_injective
    (LinearMap.ker_eq_bot.mpr hp)
  let b := Module.finBasis ℝ E
  let M := fun x => LinearMap.toMatrix b b (L.comp (A x).toLinearMap)
  have hm (i j x) : AnalyticAt ℝ (fun z => M z i j) x := by
    simp only [M, LinearMap.toMatrix_apply]
    have hv := ((ContinuousLinearMap.apply ℝ F (b j)).analyticAt _).comp (ha x)
    exact ((LinearMap.toContinuousLinearMap ((b.coord i).comp L)).analyticAt _).comp hv
  have hd (x) : AnalyticAt ℝ (fun z => (M z).det) x := by
    simp only [Matrix.det_apply']
    exact Finset.analyticAt_fun_sum _ fun σ _ => analyticAt_const.mul
      (Finset.analyticAt_fun_prod _ fun i _ => hm (σ i) i x)
  have hq : (M q).det ≠ 0 := by simp [M, hl]
  apply (analytic_dense _ hd q hq).mono
  intro z hz v w hv
  have hi := Matrix.mulVec_injective_of_isUnit
    ((Matrix.isUnit_iff_isUnit_det (M z)).mpr (isUnit_iff_ne_zero.mpr hz))
  have eq : (M z) *ᵥ (b.repr v) = (M z) *ᵥ (b.repr w) := by
    unfold M
    rw [LinearMap.toMatrix_mulVec_repr, LinearMap.toMatrix_mulVec_repr]
    exact congrArg (fun y => ⇑(b.repr (L y))) hv
  exact b.repr.injective (DFunLike.coe_injective (hi eq))

end Inversion

section Observable

variable {e : ℕ}

/-- The local block (anchors followed by extra records) and all remote records. -/
abbrev Visible (n t e a c : ℕ) :=
  KV (Fin t ⊕ Fin e) a c × KV (Fin n) a c

/-- The receiver's input and selected nonlinear outputs. -/
abbrev State (n t e a c : ℕ) :=
  KV (Fin t ⊕ Fin e) a c × (Rows n t a → Fin c → ℝ)

/-- Every row sees the anchors and remote records. The local suffix may be masked. -/
def observe (mask : Rows n t a → Finset (Fin e)) (u : Rows n t a → Fin a → ℝ)
    (x : Visible n t e a c) : State n t e a c :=
  (x.1, outputs mask u x.1 x.2)

private theorem observe_analytic (hn : n ≤ t*c) (mask : Rows n t a → Finset (Fin e))
    (u : Rows n t a → Fin a → ℝ) (x : Visible n t e a c) :
    AnalyticAt ℝ (observe mask u) x := by
  let L : Visible n t e a c →L[ℝ] KV (Fin t ⊕ Fin e) a c := ContinuousLinearMap.fst ℝ _ _
  let R : Visible n t e a c →L[ℝ] KV (Fin n) a c := ContinuousLinearMap.snd ℝ _ _
  unfold observe outputs
  refine (L.analyticAt x).prod (AnalyticAt.pi fun r => AnalyticAt.pi fun i => ?_)
  have ht : Nonempty (Fin t) := by
    by_cases h : t = 0
    · subst t
      simp at hn
      subst n
      cases r with
      | inl j => exact Fin.elim0 j
      | inr p => exact Fin.elim0 p.1
    · exact ⟨⟨0, Nat.pos_of_ne_zero h⟩⟩
  have hl (j) : AnalyticAt ℝ (fun y => mass (u r) (L y) j) x :=
    (((scoreL (u r) j).analyticAt _).comp (L.analyticAt x)).rexp'
  have hr (j) : AnalyticAt ℝ (fun y => mass (u r) (R y) j) x :=
    (((scoreL (u r) j).analyticAt _).comp (R.analyticAt x)).rexp'
  have hvl (j) : AnalyticAt ℝ (fun y => mass (u r) (L y) j * (L y j).2 i) x :=
    (hl j).mul (((valL j i).analyticAt _).comp (L.analyticAt x))
  have hvr (j) : AnalyticAt ℝ (fun y => mass (u r) (R y) j * (R y j).2 i) x :=
    (hr j).mul (((valL j i).analyticAt _).comp (R.analyticAt x))
  unfold row
  refine (((Finset.analyticAt_fun_sum Finset.univ fun j _ => hvl (.inl j)).add
    (Finset.analyticAt_fun_sum (mask r) fun j _ => hvl (.inr j))).add
    (Finset.analyticAt_fun_sum Finset.univ fun j _ => hvr j)).fun_div
    (((Finset.analyticAt_fun_sum Finset.univ fun j _ => hl (.inl j)).add
    (Finset.analyticAt_fun_sum (mask r) fun j _ => hl (.inr j))).add
    (Finset.analyticAt_fun_sum Finset.univ fun j _ => hr j)) ?_
  exact (add_pos_of_pos_of_nonneg (add_pos_of_pos_of_nonneg
    (Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty)
    (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le))
    (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)).ne'

private theorem joint_inj {E F H : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F] [NormedAddCommGroup H] [NormedSpace ℝ H]
    (f : E × F → E × H) (p : E × F) (hf : DifferentiableAt ℝ f p)
    (hfst : ∀ x, (f x).1 = x.1)
    (hi : Function.Injective (fderiv ℝ (fun y => (f (p.1, y)).2) p.2)) :
    Function.Injective (fderiv ℝ f p) := by
  let A := fderiv ℝ f p
  have h1 : (fun v => (A v).1) = fun v => v.1 := by
    have eq := hf.hasFDerivAt.fst
    simp only [hfst] at eq
    exact congrArg DFunLike.coe (eq.unique (ContinuousLinearMap.fst ℝ E F).hasFDerivAt)
  have h2 := hf.hasFDerivAt.comp (f := fun y => (p.1, y)) p.2
    ((hasFDerivAt_const (𝕜 := ℝ) p.1 p.2).prodMk (hasFDerivAt_id (𝕜 := ℝ) p.2))
  simp only [Function.comp_def] at h2
  rw [h2.snd.fderiv] at hi
  intro v w h
  have he : v.1 = w.1 := by rw [← congrFun h1 v, ← congrFun h1 w, show A v = A w from h]
  have hz : A (v-w) = 0 := by rw [map_sub, sub_eq_zero]; exact h
  have e : (0, v.2) - (0, w.2) = v-w := Prod.ext (by simp [he]) rfl
  apply Prod.ext he
  apply hi
  change (A (0, v.2)).2 = (A (0, w.2)).2
  rw [← e, map_sub, sub_eq_zero] at hz
  rw [hz]

/-- Even the known records may vary on the joint grid. Adding the local input
to the output state gives an injective derivative in all visible variables. -/
theorem observable_witness (ha : 2 ≤ a) (hn : n ≤ t*c)
    (mask : Rows n t a → Finset (Fin e)) :
    ∃ u, ∃ p : Visible n t e a c, Function.Injective (fderiv ℝ (observe mask u) p) := by
  by_cases ht : t = 0
  · subst t
    simp at hn
    subst n
    exact ⟨0, 0, joint_inj _ _ (observe_analytic (by simp) _ _ _).differentiableAt
      (fun _ => rfl) (fun _ _ _ => Subsingleton.elim _ _)⟩
  let : NeZero t := ⟨ht⟩
  obtain ⟨u, x, hi, _⟩ := remote_kv_full_rank ha hn (fun r => (mask r).card)
  let z : KV (Fin t ⊕ Fin e) a c :=
    Sum.elim (fun j => (circle ha (center j), 0)) (fun _ => 0)
  refine ⟨u, (z, x), joint_inj _ _ (observe_analytic hn _ _ _).differentiableAt
    (fun _ => rfl) ?_⟩
  have eq : (fun y => (observe mask u (z, y)).2) =
      receiver (c := c) ha (fun r => (mask r).card) u := by
    funext y r
    simp [observe, outputs, receiver, z, mass, anchors]
    rfl
  exact (congrArg (fun f => Function.Injective (fderiv ℝ f x)) eq).mpr hi

end Observable

section Table

variable {P b B e : ℕ}

/-- One independent B-bit symbol in each real coordinate of a record. -/
abbrev Word (a c B : ℕ) := (Fin a → Fin (2^B)) × (Fin c → Fin (2^B))

/-- A reader's product-diagonal basis index, own shard first. -/
abbrev Label (b a c B : ℕ) (s : Finset (Fin P)) :=
  (Fin b → Word a c B) × (s → Fin b → Word a c B)

/-- A layout enumerates the local records and the visible remote records separately. -/
structure Layout (b n t e : ℕ) (s : Finset (Fin P)) where
  /-- Put the anchors first. -/
  own : (Fin t ⊕ Fin e) ≃ Fin b
  /-- Flatten the other visible shards. -/
  other : Fin n ≃ (↥s × Fin b)

/-- The anchor test supplies a layout with the minimum number of anchors. -/
def layoutOfFits {rows : ℕ} (s : Finset (Fin P)) (h : Fits a c (s.card*b) b rows) :
    Layout b (s.card*b) (groups (s.card*b) c) (b - groups (s.card*b) c) s :=
  ⟨Fintype.equivOfCardEq (by simp [Nat.add_sub_of_le h.1]),
   Fintype.equivOfCardEq (by simp)⟩

/-- Copy the source indices to exactly the ranks which read them. -/
def shared (s : Finset (Fin P)) (r : Fin P) (x : Fin P → Fin b → Word a c B) :
    Label b a c B s := (x r, fun j => x j)

variable {s : Finset (Fin P)} (L : Layout b n t e s)

/-- Coordinate projection onto the input variables of one receiver. -/
def project (L : Layout b n t e s) (r : Fin P) :
    (Fin P → KV (Fin b) a c) →L[ℝ] Visible n t e a c :=
  LinearMap.toContinuousLinearMap {
    toFun x := (fun j => x r (L.own j), fun j => x (L.other j).1 (L.other j).2)
    map_add' _ _ := rfl
    map_smul' _ _ := rfl }

private theorem project_onto (r : Fin P) (hr : r ∉ s) :
    Function.Surjective (project (a := a) (c := c) L r) := by
  intro x
  let z (i : Fin P) (k : Fin b) := if h : i ∈ s then x.2 (L.other.symm (⟨i,h⟩,k))
    else x.1 (L.own.symm k)
  refine ⟨z, Prod.ext ?_ ?_⟩
  · funext j
    change z r (L.own j) = _
    simp [z, hr]
  · funext j
    change z (L.other j).1 (L.other j).2 = _
    simp [z, (L.other j).1.property]

private def digits (x : Word a c B) : (Fin a → ℝ) × (Fin c → ℝ) :=
  (fun i => ((x.1 i).val : ℝ), fun i => ((x.2 i).val : ℝ))

private def offset (L : Layout b n t e s) (x : Label b a c B s) : Visible n t e a c :=
  (fun j => digits (x.1 (L.own j)), fun j => digits (x.2 (L.other j).1 (L.other j).2))

/-- A global Cartesian grid, including the local records of every receiver. -/
def gridPoint (z : Fin P → KV (Fin b) a c) (h : ℝ) (x : Fin P → Fin b → Word a c B) :=
  z + h • (fun r j => digits (x r j))

private theorem digit_close {m : ℕ} (x y : Fin m)
    (h : ‖(x.val : ℝ) - y.val‖ < 1) : x = y := by
  rw [Real.norm_eq_abs, abs_lt] at h
  have hl : x.val < y.val + 1 := by exact_mod_cast (show (x.val : ℝ) < y.val + 1 by linarith)
  have hr : y.val < x.val + 1 := by exact_mod_cast (show (y.val : ℝ) < x.val + 1 by linarith)
  omega

private theorem word_close (x y : Word a c B) (h : ‖digits x - digits y‖ < 1) : x = y := by
  apply Prod.ext
  · exact funext fun i => digit_close _ _
      ((norm_le_pi_norm _ i).trans_lt ((norm_fst_le _).trans_lt h))
  · exact funext fun i => digit_close _ _
      ((norm_le_pi_norm _ i).trans_lt ((norm_snd_le _).trans_lt h))

private theorem grid_spacing (z : Visible n t e a c) (h : ℝ) (hh : 0 < h)
    (x y : Label b a c B s) (hne : x ≠ y) :
    h ≤ ‖(z + h • offset L x) - (z + h • offset L y)‖ := by
  rw [add_sub_add_left_eq_sub, ← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_pos hh]
  apply le_mul_of_one_le_right hh.le
  by_contra! hlt
  apply hne
  apply Prod.ext
  · funext k
    obtain ⟨j, rfl⟩ := L.own.surjective k
    exact word_close _ _ ((norm_le_pi_norm _ j).trans_lt ((norm_fst_le _).trans_lt hlt))
  · funext i k
    obtain ⟨j, hj⟩ := L.other.surjective (i,k)
    have hw : x.2 (L.other j).1 (L.other j).2 = y.2 (L.other j).1 (L.other j).2 :=
      word_close _ _ ((norm_le_pi_norm _ j).trans_lt ((norm_snd_le _).trans_lt hlt))
    simpa [hj] using hw

/-- A local table maps visible symbols to the actual input/output basis state. -/
def localTable (L : Layout b n t e s) (r : Fin P) (mask : Rows n t a → Finset (Fin e))
    (u : Rows n t a → Fin a → ℝ) (z : Fin P → KV (Fin b) a c) (h : ℝ)
    (x : Label b a c B s) :=
  observe mask u (project L r z + h • offset L x)

private theorem table_cert (ha : 2 ≤ a) (hn : n ≤ t*c) (r : Fin P) (hr : r ∉ s)
    (mask : Rows n t a → Finset (Fin e)) :
    ∃ u, IsOpen {z : Fin P → KV (Fin b) a c |
      Function.Injective (fderiv ℝ (observe mask u) (project L r z))} ∧
      Dense {z : Fin P → KV (Fin b) a c |
      Function.Injective (fderiv ℝ (observe mask u) (project L r z))} := by
  obtain ⟨u, p, hp⟩ := observable_witness ha hn mask
  exact ⟨u, joint_rank_dense _ (project_onto L r hr) _ (observe_analytic hn mask u) p hp⟩

private theorem table_decoder (B : ℕ) (hn : n ≤ t*c) (r : Fin P)
    (mask : Rows n t a → Finset (Fin e)) (u : Rows n t a → Fin a → ℝ)
    (z : Fin P → KV (Fin b) a c)
    (hi : Function.Injective (fderiv ℝ (observe mask u) (project L r z))) :
    ∀ᶠ μ in 𝓝[>] (0 : ℝ), ∀ᶠ h in 𝓝[>] (0 : ℝ),
      ∃ D : State n t e a c → Label b a c B s, ∀ x y,
        ‖y - localTable L r mask u z h x‖ < μ*h/2 → D y = x := by
  obtain ⟨k, hk, ε, he, hl⟩ := inverse_ball _ (observe_analytic hn mask u) _ hi
  filter_upwards [mem_nhdsWithin_of_mem_nhds (gt_mem_nhds hk), self_mem_nhdsWithin]
    with μ hμ hp
  have inside : ∀ᶠ h in 𝓝[>] (0 : ℝ), ∀ x : Label b a c B s,
      project L r z + h • offset L x ∈ Metric.ball (project L r z) ε := by
    refine eventually_all.mpr fun x => ?_
    have hc : Continuous (fun h : ℝ => project L r z + h • offset L x) := by fun_prop
    exact mem_nhdsWithin_of_mem_nhds (hc.continuousAt
      (Metric.isOpen_ball.mem_nhds (by simp [he])))
  filter_upwards [inside, self_mem_nhdsWithin] with h hh hh'
  refine local_inverse_grid_retrieval (fun x => project L r z + h • offset L x)
    (observe mask u) (Metric.ball (project L r z) ε) hp hh (grid_spacing L _ _ hh') ?_
  intro x hx y hy
  exact (mul_le_mul_of_nonneg_right (le_of_lt hμ) (norm_nonneg _)).trans (hl x hx y hy)

/-- A support relabeling at one site, together with a decoder valid under approximation. -/
def Relabeled (B : ℕ) (L : Layout b n t e s) (r : Fin P)
    (mask : Rows n t a → Finset (Fin e)) (u : Rows n t a → Fin a → ℝ)
    (z : Fin P → KV (Fin b) a c) (h μ : ℝ) : Prop :=
  (∃ relabel : Label b a c B s ≃ Set.range (localTable (B := B) L r mask u z h),
    ∀ x : Fin P → Fin b → Word a c B, (relabel (shared s r x)).val =
      observe mask u (project L r (gridPoint z h x))) ∧
  ∃ D : State n t e a c → Label b a c B s, ∀ x y,
    ‖y - localTable L r mask u z h x‖ < μ*h/2 → D y = x

/-- Simultaneous finite-alphabet lift. The equalities hold term by term in the
sum of basis tensors over the global Cartesian product. Each source index goes
to itself and all the sites that list it in S, with no other dependencies. -/
theorem cp_grid_shared_diagonal (B : ℕ) (ha : 2 ≤ a)
    (S : Fin P → Finset (Fin P)) (hs : ∀ r, r ∉ S r)
    {N T E : Fin P → ℕ} (layouts : ∀ r, Layout b (N r) (T r) (E r) (S r))
    (hc : ∀ r, N r ≤ T r * c) (mask : ∀ r, Rows (N r) (T r) a → Finset (Fin (E r))) :
    ∃ (u : ∀ r, Rows (N r) (T r) a → Fin a → ℝ) (z : Fin P → KV (Fin b) a c),
      ∃ h > (0 : ℝ), ∃ μ > (0 : ℝ), ∀ r,
        Relabeled B (layouts r) r (mask r) (u r) z h μ := by
  choose u hu using fun r => table_cert (layouts r) ha (hc r) r (hs r) (mask r)
  obtain ⟨z, hz⟩ := (dense_iInter_of_isOpen (fun r => (hu r).1) (fun r => (hu r).2)).nonempty
  have H := eventually_all.mpr fun r => table_decoder (layouts r) B (hc r)
    r (mask r) (u r) z (Set.mem_iInter.mp hz r)
  have pos : ∀ᶠ x in 𝓝[>] (0 : ℝ), 0 < x := self_mem_nhdsWithin
  obtain ⟨μ, hm, hμ⟩ := (pos.and H).exists
  obtain ⟨h, hh, hh'⟩ := (pos.and (eventually_all.mpr hμ)).exists
  refine ⟨u, z, h, hh, μ, hm, fun r => ⟨?_, hh' r⟩⟩
  obtain ⟨D, hd⟩ := hh' r
  let f := localTable (B := B) (layouts r) r (mask r) (u r) z h
  have inv : Function.LeftInverse D f := fun x => hd x _ (by
    simp only [f, sub_self, norm_zero]; positivity)
  exact ⟨Equiv.ofInjective f inv.injective, fun _ => rfl⟩

/-- Full CP reads all other sources. -/
def peers (r : Fin P) := Finset.univ.erase r

/-- The full product has a single common index of dimension 2^(BN(a+c)). -/
theorem full_diagonal_index (r : Fin P) :
    Fintype.card (Fin P → Fin b → Word a c B) = 2^(B*(P*b)*(a+c)) ∧
    Function.Bijective (shared (a := a) (c := c) (b := b) (B := B) (peers r) r) := by
  constructor
  · simp only [Word, Fintype.card_fun, Fintype.card_fin, Fintype.card_prod,
      ← pow_add, ← pow_mul]
    congr 1
    ring
  constructor
  · intro x y h
    funext i
    by_cases hi : i = r
    · subst i
      exact congrArg Prod.fst h
    · exact congrFun (congrArg Prod.snd h) ⟨i, by simp [peers, hi]⟩
  · intro x
    refine ⟨fun i => if h : i ∈ peers r then x.2 ⟨i,h⟩ else x.1, Prod.ext ?_ ?_⟩
    · simp [shared, peers]
    · funext i
      simp [shared]

/-- The ATG product-diagonal law in binary units. Δ gives the diagonal value
per bit on each nonempty reader set. -/
def diagonalValue (S : Fin P → Finset (Fin P)) (size : Fin P → ℕ)
    (Δ : Finset (Fin P) → ℝ) :=
  ∑ j, Real.log (size j) / Real.log 2 * Δ (Finset.univ.filter (fun r => j = r ∨ j ∈ S r))

/-- Equations 20 and 21. Unequal shard widths are allowed in the suffix formula. -/
theorem diagonal_spectra (P B b a c : ℕ) (bits : Fin P → ℕ) (Δ : Finset (Fin P) → ℝ) :
    diagonalValue peers (fun _ => 2^(B*b*(a+c))) Δ =
      ((B*(P*b)*(a+c) : ℕ) : ℝ) * Δ Finset.univ ∧
    diagonalValue Finset.Iio (fun j => 2^(bits j)) Δ =
      ∑ j, (bits j : ℝ) * Δ (Finset.Ici j) := by
  have log (m : ℕ) : Real.log ((2^m : ℕ) : ℝ) / Real.log 2 = (m : ℝ) := by
    push_cast
    rw [Real.log_pow, mul_div_cancel_right₀ _ (Real.log_pos (by norm_num : (1 : ℝ) < 2)).ne']
  have full (j : Fin P) : Finset.univ.filter (fun r => j = r ∨ j ∈ peers r) = Finset.univ := by
    ext r
    simp [peers, or_not]
  have suffix (j : Fin P) :
      Finset.univ.filter (fun r => j = r ∨ j ∈ Finset.Iio r) = Finset.Ici j := by
    ext r
    simp [le_iff_eq_or_lt]
  simp only [diagonalValue, log, full, suffix, and_true, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  push_cast
  ring

/-- Fixed-length bit transcripts distinguishing all the required labels at fixed own input. -/
def Reads (b a c B : ℕ) (S : Fin P → Finset (Fin P)) (r : Fin P → ℕ) : Prop :=
  ∀ i, ∃ msg : (Fin P → Fin b → Word a c B) → Fin (2^(r i)),
    ∀ x y, x i = y i → msg x = msg y → shared (S i) i x = shared (S i) i y

private theorem bits_at {S : Fin P → Finset (Fin P)} {r : Fin P → ℕ}
    (h : Reads b a c B S r) (i : Fin P) (hi : i ∉ S i) :
    (S i).card * b * (B*(a+c)) ≤ r i := by
  obtain ⟨msg, hm⟩ := h i
  let put (v : ↥(S i) → Fin b → Word a c B) (j : Fin P) :=
    if h : j ∈ S i then v ⟨j,h⟩ else 0
  have hin : Function.Injective (msg ∘ put) := by
    intro v w he
    have hv := congrArg Prod.snd (hm (put v) (put w) (by simp [put, hi]) he)
    simpa [shared, put] using hv
  have hc := Fintype.card_le_of_injective _ hin
  simp only [Word, Fintype.card_fun, Fintype.card_fin, Fintype.card_prod, Fintype.card_coe,
    ← pow_add, ← pow_mul, Nat.pow_le_pow_iff_right (by decide : 1 < 2)] at hc
  exact le_trans (le_of_eq (by ring)) hc

/-- Compulsory total bit receipts in full and ordered causal CP, N = P b. -/
theorem grid_bit_bounds (r q : Fin P → ℕ) (hr : Reads b a c B peers r)
    (hq : Reads b a c B Finset.Iio q) :
    (P-1)*B*(P*b)*(a+c) ≤ ∑ i, r i ∧ (P-1)*B*(P*b)*(a+c)/2 ≤ ∑ i, q i := by
  constructor
  · have h := Finset.sum_le_sum (s := Finset.univ) fun i =>
      fun _ => bits_at hr i (by simp [peers])
    simp [peers] at h
    exact le_trans (le_of_eq (by ring)) h
  · have h := Finset.sum_le_sum (s := Finset.univ) fun i =>
      fun _ => bits_at hq i (by simp)
    simp only [Fin.card_Iio, triangular] at h
    exact le_trans (le_of_eq (by congr 1; ring)) h

/-- An approximation computed from the incoming bits and own input meets
the counting hypothesis as soon as it is inside the certified error radius. -/
theorem table_forces_reads {S : Fin P → Finset (Fin P)} {N T E : Fin P → ℕ}
    {layouts : ∀ i, Layout b (N i) (T i) (E i) (S i)}
    {mask : ∀ i, Rows (N i) (T i) a → Finset (Fin (E i))}
    {u : ∀ i, Rows (N i) (T i) a → Fin a → ℝ} {z : Fin P → KV (Fin b) a c}
    {h μ : ℝ} (cert : ∀ i, Relabeled B (layouts i) i (mask i) (u i) z h μ)
    (r : Fin P → ℕ)
    (msg : ∀ i, (Fin P → Fin b → Word a c B) → Fin (2^(r i)))
    (read : ∀ i, (Fin b → Word a c B) → Fin (2^(r i)) → State (N i) (T i) (E i) a c)
    (err : ∀ i x, ‖read i (x i) (msg i x) -
      observe (mask i) (u i) (project (layouts i) i (gridPoint z h x))‖ < μ*h/2) :
    Reads b a c B S r := by
  intro i
  obtain ⟨D, hd⟩ := (cert i).2
  have eq (x) := hd (shared (S i) i x) (read i (x i) (msg i x)) (err i x)
  refine ⟨msg i, fun x y hx hm => ?_⟩
  rw [← eq x, ← eq y, hx, hm]

end Table

section Decode

variable {G b p : ℕ}

/-- Effective queries and keys of the nonroot shards. -/
abbrev DecodeInput (p G b a : ℕ) :=
  (Fin G → Fin a → ℝ) × (Fin p → Fin b → Fin a → ℝ)

/-- A shard submatrix with a supplied global normalizer for each query. -/
def shardWeights (x : DecodeInput p G b a) (s : Fin p) (Z : Fin G → ℝ) :
    Matrix (Fin G) (Fin b) ℝ :=
  Matrix.of fun i j => Real.exp (x.1 i ⬝ᵥ x.2 s j) / Z i

private def minor (hb : G ≤ b) (s : Fin p) (x : DecodeInput p G b a) :
    Matrix (Fin G) (Fin G) ℝ :=
  Matrix.of fun i j => Real.exp (x.1 i ⬝ᵥ x.2 s (Fin.castLE hb j))

private theorem analytic_minor (hb : G ≤ b) (s : Fin p) (x : DecodeInput p G b a) :
    AnalyticAt ℝ (fun y => (minor hb s y).det) x := by
  have h (i j) : AnalyticAt ℝ (fun y => minor hb s y i j) x := by
    simp only [minor, Matrix.of_apply, dotProduct]
    apply AnalyticAt.rexp'
    apply Finset.analyticAt_fun_sum
    intro k _
    let q : DecodeInput p G b a →ₗ[ℝ] ℝ :=
      { toFun y := y.1 i k
        map_add' _ _ := rfl
        map_smul' _ _ := rfl }
    let v : DecodeInput p G b a →ₗ[ℝ] ℝ :=
      { toFun y := y.2 s (Fin.castLE hb j) k
        map_add' _ _ := rfl
        map_smul' _ _ := rfl }
    exact ((LinearMap.toContinuousLinearMap q).analyticAt x).fun_mul
      ((LinearMap.toContinuousLinearMap v).analyticAt x)
  simp only [Matrix.det_apply']
  exact Finset.analyticAt_fun_sum _ fun σ _ => analyticAt_const.mul
    (Finset.analyticAt_fun_prod _ fun i _ => h (σ i) i)

private theorem minor_exists (ha : 2 ≤ a) (hb : G ≤ b) (s : Fin p) :
    ∃ x : DecodeInput p G b a, (minor hb s x).det ≠ 0 := by
  let g : Fin G → Fin 1 := fun _ => 0
  let k (T : ℝ) (j : Fin G) := circle ha (drift (center (g j)) (delta j) T)
  let x (T : ℝ) : DecodeInput p G b a :=
    (fun i => fast ha g i T, fun _ => Function.extend (Fin.castLE hb) (k T) 0)
  let M (T : ℝ) := (Real.exp (T^6))⁻¹ • minor hb s (x T)
  have ht : Tendsto (fun T => (M T).row) atTop (𝓝 (1 : Matrix (Fin G) (Fin G) ℝ).row) := by
    refine tendsto_pi_nhds.mpr fun i => tendsto_pi_nhds.mpr fun j => ?_
    simp only [M, Matrix.row, Matrix.smul_apply, minor, Matrix.of_apply, x,
      (Fin.castLE_injective hb).extend_apply, smul_eq_mul, Matrix.one_apply]
    simpa only [fastW, Real.exp_sub, div_eq_mul_inv, mul_comm, eq_comm] using!
      fast_weight ha g i j
  obtain ⟨T, hT⟩ := (ht.eventually (Matrix.linearIndependent_rows_iff_isUnit.mpr
    (isUnit_one : IsUnit (1 : Matrix (Fin G) (Fin G) ℝ))).eventually).exists
  have h := ((M T).isUnit_iff_isUnit_det.mp
    (Matrix.linearIndependent_rows_iff_isUnit.mp hT)).ne_zero
  unfold M at h
  rw [Matrix.det_smul] at h
  exact ⟨x T, right_ne_zero_of_mul h⟩

/-- With at least G keys per shard, full value rank is generic simultaneously
for every nonroot shard, regardless of the other terms in the softmax denominator. -/
theorem generic_decode_rank (ha : 2 ≤ a) (hb : G ≤ b) (p : ℕ) :
    Dense {x : DecodeInput p G b a | ∀ (s : Fin p) (Z : Fin G → ℝ),
      (∀ i, Z i ≠ 0) → (shardWeights x s Z).rank = G} := by
  let S (s : Fin p) := {x : DecodeInput p G b a | (minor hb s x).det ≠ 0}
  have ho (s) : IsOpen (S s) := isOpen_ne_fun
    (continuous_iff_continuousAt.mpr fun z => (analytic_minor hb s z).continuousAt)
    continuous_const
  have hd (s) : Dense (S s) := by
    obtain ⟨x, hx⟩ := minor_exists ha hb s
    exact analytic_dense _ (analytic_minor hb s) x hx
  apply (dense_iInter_of_isOpen ho hd).mono
  intro x hx s Z hZ
  let A := shardWeights x s Z
  have eq : A.submatrix id (Fin.castLE hb) =
      Matrix.diagonal (fun i => (Z i)⁻¹) * minor hb s x := by
    ext i j
    simp [A, shardWeights, Matrix.diagonal_mul, minor, div_eq_mul_inv, mul_comm]
  have h := A.rank_submatrix_le id (Fin.castLE hb)
  rw [eq, Matrix.rank_mul_eq_right_of_isUnit_det _ _ (by
    rw [Matrix.det_diagonal, isUnit_iff_ne_zero]
    exact Finset.prod_ne_zero_iff.mpr fun i _ => inv_ne_zero (hZ i)),
    Matrix.rank_of_isUnit _ (((minor hb s x).isUnit_iff_isUnit_det).mpr
      (isUnit_iff_ne_zero.mpr (Set.mem_iInter.mp hx s)))] at h
  simpa using le_antisymm A.rank_le_card_height h

end Decode

end

end MLResearch.GQARemoteKVJacobianAndCommunication

