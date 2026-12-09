/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.GDNContractiveQuantAndDecay
import Mathlib.Analysis.Matrix.Normed

/-! # GDN state geometry, query obstruction and triangular solve bounds

States have key rows and value columns. The state norm is Frobenius.
The WY section uses the induced maximum absolute row sum instead.
All time indices start at zero and all algebra is over the reals.
-/

namespace MLResearch.QFNRegimeStratifiedGDNStateAndStationarity

open Finset GDNContractiveQuantAndDecay
open scoped NNReal
noncomputable section

variable {d v : ℕ}

/-- A rectangular key-by-value state with real entries. -/
abbrev State (d v : ℕ) := Matrix (Fin d) (Fin v) ℝ

section Geometry
open scoped Matrix.Norms.Frobenius

private lemma frob_coords (S : State d v) : ‖S‖ = √(frobSq S) := by
  rw [Matrix.frobenius_norm_def, Real.sqrt_eq_rpow]
  simp_rw [Real.rpow_two, Real.norm_eq_abs, sq_abs]
  rw [sum_comm]
  rfl

/-- In key-row coordinates the erased component is the projection of the old columns onto k. -/
theorem residual_write (a b : ℝ) (S : State d v) (k : Fin d → ℝ) (y : Fin v → ℝ) :
    (fun i j => deltaMat a b k S i j + b * k i * y j) =
      a • S + Matrix.vecMulVec (b • k) (fun j => y j - a * readout S k j) := by
  funext i j
  simp [deltaMat, deltaOp, dot, readout, Matrix.vecMulVec, mul_comm (k _)]
  ring

/-- Removing a unit write direction cancels any outer product along it, even for signed writes. -/
theorem projected_write_bound (S : State d v) (u : Fin d → ℝ) (w : Fin v → ℝ)
    {a : ℝ} (ha : 0 ≤ a) (hu : normSq u = 1) :
    √(frobSq (deltaMat 1 1 u (a • S + Matrix.vecMulVec u w))) ≤ a * ‖S‖ := by
  have h (j : Fin v) : dot u (fun i => (a • S + Matrix.vecMulVec u w) i j) =
      a * dot u (fun i => S i j) + w j := by
    unfold dot
    have hterm (i : Fin d) : u i * ((a • S + Matrix.vecMulVec u w) i j) =
        a * (u i * S i j) + (u i)^2 * w j := by
      simp [Matrix.vecMulVec]; ring
    simp_rw [hterm]
    rw [sum_add_distrib, ← mul_sum, ← sum_mul]
    change _ + normSq u * w j = _
    rw [hu, one_mul]
  have heq : deltaMat 1 1 u (a • S + Matrix.vecMulVec u w) = deltaMat a 1 u S := by
    funext i j
    simp only [deltaMat, deltaOp, h]
    simp [Matrix.vecMulVec]
    ring
  rw [heq, frob_coords]
  exact deltaMat_frob_le _ _ _ _ ha zero_le_one (by rw [hu]; norm_num)

/-- The last n outer writes factor through Fin n. The older state has its exact decay product. -/
theorem write_factorization (S : ℕ → State d v) (a : ℕ → ℝ)
    (u : ℕ → Fin d → ℝ) (w : ℕ → Fin v → ℝ)
    (step : ∀ t, S (t+1) = a t • S t + Matrix.vecMulVec (u t) (w t)) (n : ℕ) :
    ∃ (U : State d n) (V : State n v),
      S n = (∏ t ∈ range n, a t) • S 0 + U * V := by
  induction n with
  | zero => exact ⟨0, 0, by simp⟩
  | succ n ih =>
    obtain ⟨U, V, h⟩ := ih
    refine ⟨fun i => Fin.cons (u n i) (U i), Fin.cons (w n) (fun t j => a n * V t j), ?_⟩
    rw [step, h, prod_range_succ]
    funext i j
    change a n * ((∏ t ∈ range n, a t) * S 0 i j + ∑ t : Fin n, U i t * V t j) +
      u n i * w n j = (∏ t ∈ range n, a t) * a n * S 0 i j +
        ∑ t : Fin (n+1), (Fin.cons (u n i) (U i) : Fin (n+1) → ℝ) t *
          (Fin.cons (w n) (fun l j => a n * V l j) : Fin (n+1) → Fin v → ℝ) t j
    rw [Fin.sum_univ_succ]
    simp only [Fin.cons_zero, Fin.cons_succ]
    simp_rw [show ∀ t : Fin n, U i t * (a n * V t j) = a n * (U i t * V t j) by
      intro t; ring]
    rw [← mul_sum]
    ring

/-- A genuine rank-at-most-n approximant has absolute Frobenius tail at most cap^n times
the incoming norm on any window whose decays lie in [0,cap]. -/
theorem geometric_rank_tail (S : ℕ → State d v) (a : ℕ → ℝ)
    (u : ℕ → Fin d → ℝ) (w : ℕ → Fin v → ℝ)
    (step : ∀ t, S (t+1) = a t • S t + Matrix.vecMulVec (u t) (w t))
    (n : ℕ) {cap : ℝ} (ha : ∀ t ∈ range n, 0 ≤ a t ∧ a t ≤ cap) :
    ∃ R : State d v, R.rank ≤ n ∧ ‖S n - R‖ ≤ cap^n * ‖S 0‖ := by
  obtain ⟨U, V, h⟩ := write_factorization S a u w step n
  refine ⟨U * V, (Matrix.rank_mul_le_left _ _).trans (by simpa using U.rank_le_card_width), ?_⟩
  rw [h, add_sub_cancel_right, norm_smul, Real.norm_eq_abs,
    abs_of_nonneg (prod_nonneg fun i hi => (ha i hi).1)]
  apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
  simpa using Finset.prod_le_prod₀ (fun i hi => (ha i hi).1) (fun i hi => (ha i hi).2)

/-- The fast three-step bound and a reachable two-write state of nonzero determinant. -/
theorem fast_three_writes : (0.102 : ℝ)^3 = 0.001061208 ∧ (0.102 : ℝ)^3 < 0.0011 ∧
    Matrix.det (Matrix.of (gdnRollout (d := 2) (v := 2) (fun _ => 0.102) (fun _ => 1)
      coordinateWrite coordinateWrite 0 2)) = 0.102 := by
  refine ⟨by norm_num, by norm_num, ?_⟩
  rw [Matrix.det_fin_two]
  norm_num [Matrix.of_apply, gdnRollout, deltaMat, deltaOp, dot, coordinateWrite, Fin.sum_univ_two]

/-- The storage fraction for two dense rank factors of a square matrix. -/
theorem factor_fraction (r d : ℝ) (hd : 0 < d) : (2*r*d)/d^2 = 2*r/d := by
  field_simp

/-- Exact compression multiples at the two small fast-head ranks. -/
theorem fast_factor_savings : 1 / (2 * 1 / 128 : ℝ) = 64 ∧ 1 / (2 * 4 / 128 : ℝ) = 16 := by
  norm_num

end Geometry

/-- A query's directional gain as a fraction of the top singular gain. -/
def alignment (signal spectral query : ℝ) := signal / (spectral * query)

/-- Spectral relative tail divided by query alignment bounds the relative retrieval error.
Here T and E act from query space to value space (transposed storage). -/
theorem spectral_query_bound {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
    [NormedAddCommGroup Y] [NormedSpace ℝ Y] (T E : X →L[ℝ] Y) (q : X)
    (ht : 0 < ‖T‖) (hq : 0 < ‖q‖) (hy : 0 < ‖T q‖) :
    ‖E q‖ / ‖T q‖ ≤ (‖E‖ / ‖T‖) / alignment ‖T q‖ ‖T‖ ‖q‖ := by
  unfold alignment
  calc
    _ ≤ (‖E‖ * ‖q‖) / ‖T q‖ := div_le_div_of_nonneg_right (E.le_opNorm q) hy.le
    _ = _ := by field_simp

/-- Converting a relative Frobenius tail to query error introduces the Frobenius-to-spectral
ratio of the full state in addition to reciprocal alignment. -/
theorem frobenius_query_bound (S E : State d v) (q : Fin d → ℝ) {s : ℝ}
    (hs : 0 < s) (hf : 0 < √(frobSq S)) (hq : 0 < √(normSq q))
    (hy : 0 < √(normSq (readout S q))) :
    √(normSq (readout E q)) / √(normSq (readout S q)) ≤
      (√(frobSq E) / √(frobSq S)) * (√(frobSq S) / s) /
        alignment (√(normSq (readout S q))) s (√(normSq q)) := by
  calc
    _ ≤ (√(frobSq E) * √(normSq q)) / √(normSq (readout S q)) :=
      div_le_div_of_nonneg_right (readout_error_le E q) hy.le
    _ = _ := by unfold alignment; field_simp

/-- Singular coordinates for r retained unit singular values and one discarded singular value. -/
def spectrum (r : ℕ) (e : ℝ) : Fin (r+1) → ℝ := Fin.snoc (fun _ => 1) e

/-- The final left singular vector reads only the discarded coordinate at every truncation rank r. -/
theorem orthogonal_query_witness (r : ℕ) {e : ℝ} (he : 0 < e) (_he1 : e < 1) :
    let q : Fin (r+1) → ℝ := Fin.snoc (fun _ => 0) 1
    let y := fun i => spectrum r e i * q i
    let z := fun i => spectrum r 0 i * q i
    √(normSq (y - z)) / √(normSq y) = 1 ∧
      √(normSq (spectrum r e - spectrum r 0)) / √(normSq (spectrum r e)) =
        e / √((r : ℝ) + e^2) ∧ (r ≠ 0 → e / √((r : ℝ) + e^2) < 1) := by
  dsimp only
  simp [normSq, spectrum, Fin.sum_univ_castSucc, Real.sqrt_sq he.le, he.ne']
  intro hr
  exact (div_lt_one (Real.sqrt_pos.mpr (by positivity))).2
    ((Real.lt_sqrt he.le).2 (by have : 0 < (r : ℝ) := by exact_mod_cast Nat.pos_of_ne_zero hr
                                linarith))

/-- At uniform rank 16 even a one-percent last singular value permits a full retrieval miss
with a relative Frobenius tail below one quarter of one percent. -/
theorem rank_sixteen_obstruction :
    let q : Fin 17 → ℝ := Fin.snoc (fun _ => 0) 1
    let y := fun i => spectrum 16 0.01 i * q i
    let z := fun i => spectrum 16 0 i * q i
    √(normSq (y - z)) / √(normSq y) = 1 ∧
      √(normSq (spectrum 16 0.01 - spectrum 16 0)) / √(normSq (spectrum 16 0.01)) < 0.0025 ∧
      (0.01 : ℝ) / alignment 0.01 1 1 = 1 := by
  have witness := orthogonal_query_witness 16 (by norm_num : 0 < (0.01 : ℝ)) (by norm_num)
  refine ⟨witness.1, witness.2.1.trans_lt ?_, by norm_num [alignment]⟩
  have h : (4 : ℝ) < √(16 + (0.01 : ℝ)^2) := (Real.lt_sqrt (by norm_num)).2 (by norm_num)
  apply (div_lt_iff₀ (by positivity)).2
  norm_num only [Nat.cast_ofNat]
  linarith

/-- Nested discarded sets order the error energies. Taking the larger set to be the whole
spectrum bounds relative SVD readout loss by one, attained by the orthogonal query. -/
theorem nested_query_tails {ι : Type*} (small large : Finset ι) (h : small ⊆ large)
    (s q : ι → ℝ) :
    (∑ i ∈ small, (s i * q i)^2) ≤ ∑ i ∈ large, (s i * q i)^2 ∧
    (0 < ∑ i ∈ large, (s i*q i)^2 →
      √(∑ i ∈ small, (s i*q i)^2) / √(∑ i ∈ large, (s i*q i)^2) ≤ 1) := by
  have hsub := sum_le_sum_of_subset_of_nonneg (f := fun i => (s i * q i)^2) h
    (fun _ _ _ => sq_nonneg _)
  exact ⟨hsub, fun hp => (div_le_one (Real.sqrt_pos.mpr hp)).2 (Real.sqrt_le_sqrt hsub)⟩

/-- A fixed diagonal gate with entries bounded by g transports the two-point RMS bound. -/
theorem gated_rms_bound (x y gate : Fin d → ℝ) {eps g : ℝ}
    (he : 0 < eps) (hd : 0 < d) (hg : 0 ≤ g) (hgate : ∀ i, |gate i| ≤ g) :
    √(normSq (fun i => gate i * (rmsNorm eps x i - rmsNorm eps y i))) ≤
      g * ((2 * √(d : ℝ) / max (√(normSq x + d * eps)) (√(normSq y + d * eps))) *
        √(normSq (fun i => x i - y i))) := by
  let z := fun i => rmsNorm eps x i - rmsNorm eps y i
  have h : normSq (fun i => gate i * z i) ≤ g^2 * normSq z := by
    unfold normSq
    rw [mul_sum]
    exact sum_le_sum fun i _ => by
      rw [mul_pow]
      exact mul_le_mul_of_nonneg_right (by simpa using pow_le_pow_left₀ (abs_nonneg _) (hgate i) 2)
        (sq_nonneg _)
  refine (Real.sqrt_le_sqrt h).trans ?_
  rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hg]
  exact mul_le_mul_of_nonneg_left (rmsnorm_lipschitz_le x y he hd) hg

/-- A certified two-point gate gain G and downstream operator norm give a router margin test. -/
theorem downstream_margin {X Y : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
    [NormedAddCommGroup Y] [NormedSpace ℝ Y] (P : X →L[ℝ] Y) (gap : Y →L[ℝ] ℝ)
    (delta : X) {G err margin : ℝ} (h : ‖delta‖ ≤ G * err)
    (hm : ‖gap‖ * (‖P‖ * (G * err)) < margin) : 0 < margin + gap (P delta) := by
  have hb := (gap.le_opNorm (P delta)).trans (mul_le_mul_of_nonneg_left
    ((P.le_opNorm delta).trans (mul_le_mul_of_nonneg_left h (norm_nonneg _))) (norm_nonneg _))
  rw [Real.norm_eq_abs] at hb
  linarith [neg_abs_le (gap (P delta))]

/-- Fractions of the dense baseline in equal-precision, metadata-free two-factor storage. -/
def budget (fast mid slow rf rm d : ℝ) := fast*(2*rf/d) + mid*(2*rm/d) + slow

/-- Counting scalars before division by dense storage yields exactly the weighted fractions. -/
theorem stratified_bytes (f m s rf rm d : ℝ) (hd : 0 < d) (hn : 0 < f+m+s) :
    (f*(2*rf*d) + m*(2*rm*d) + s*d^2) / ((f+m+s)*d^2) =
      budget (f/(f+m+s)) (m/(f+m+s)) (s/(f+m+s)) rf rm d := by
  unfold budget
  field_simp

/-- Keeping slow states dense gives a byte floor for any nonnegative factor sizes. -/
theorem dense_slow_floor {f m rf rm d : ℝ} (s : ℝ) (hf : 0 ≤ f) (hm : 0 ≤ m)
    (hrf : 0 ≤ rf) (hrm : 0 ≤ rm) (hd : 0 < d) : s ≤ budget f m s rf rm d := by
  unfold budget
  linarith [mul_nonneg hf (show 0 ≤ 2*rf/d by positivity),
    mul_nonneg hm (show 0 ≤ 2*rm/d by positivity)]

/-- The reciprocal budget cannot exceed the reciprocal slow-head fraction. -/
theorem compression_ceiling {b : ℝ} (h : 704/1728 ≤ b) : 1/b ≤ 1728/704 := by
  apply (div_le_iff₀ (by linarith : 0 < b)).2
  linarith

/-- Exact budget at the representative pair of factor ranks. -/
theorem qfn_budget : budget (266/1728) (758/1728) (704/1728) 2 32 128 = 17461/27648 ∧
    1.58 < (27648/17461 : ℝ) ∧ (27648/17461 : ℝ) < 1.59 := by norm_num [budget]

/-- Linear bandwidth model. Net speedup exceeds a target precisely at this saved-time crossover. -/
theorem speedup_crossover (total state fraction overhead target : ℝ)
    (hnew : 0 < total - state*(1-fraction) + overhead) (ht : 0 < target) :
    target < total/(total - state*(1-fraction) + overhead) ↔
      overhead + total*(1 - 1/target) < state*(1-fraction) := by
  rw [lt_div_iff₀ hnew]
  constructor <;> intro h
  · apply (mul_lt_mul_iff_right₀ ht).mp
    field_simp
    linarith
  · have h' := (mul_lt_mul_iff_right₀ ht).mpr h
    field_simp at h'
    linarith

/-- TP=4 timing bounds even with free processing and every state byte eliminated. -/
theorem tp4_time_ceiling {t : ℝ} (hlo : 0.084 ≤ t) (hhi : t ≤ 0.120) :
    t/6.70 < 0.018 ∧ 6.70/(6.70-t) < 1.019 ∧ 0.004 < t := by
  refine ⟨(div_lt_iff₀ (by norm_num)).2 (by linarith),
    (div_lt_iff₀ (by linarith)).2 (by linarith), by linarith⟩

/-- Capacity crossover for batch B and a byte allowance M, with exact binary-unit conversions. -/
theorem batch_capacity (B M f : ℝ) (hf : 0 < f) :
    (B*(36*48*128^2*4)*f ≤ M ↔ B ≤ M/(113246208*f)) ∧
    64*(113246208 : ℝ)/1024^3 = 6.75 ∧ 128*(113246208 : ℝ)/1024^3 = 13.5 := by
  refine ⟨?_, by norm_num, by norm_num⟩
  rw [le_div_iff₀ (by positivity)]
  norm_num
  ring_nf

section Drift
open scoped Matrix.Norms.Frobenius

private lemma outer_frob (k : Fin d → ℝ) (r : Fin v → ℝ) (hk : normSq k = 1) :
    ‖Matrix.vecMulVec k r‖ = √(normSq r) := by
  rw [frob_coords]
  congr 1
  unfold frobSq normSq
  apply sum_congr rfl
  intro j _
  simp only [Matrix.vecMulVec_apply, mul_pow, ← sum_mul]
  change normSq k * _ = _
  rw [hk, one_mul]

/-- Triangle inequality for decay plus a unit-key residual write, relative to the previous state. -/
theorem relative_state_drift (S : State d v) (k : Fin d → ℝ) (r : Fin v → ℝ)
    {a b : ℝ} (ha : a ≤ 1) (hb : 0 ≤ b) (hk : normSq k = 1) (hs : 0 < ‖S‖) :
    ‖a • S + b • Matrix.vecMulVec k r - S‖ / ‖S‖ ≤
      (1-a) + b * √(normSq r) / ‖S‖ := by
  have heq : a • S + b • Matrix.vecMulVec k r - S =
      (a-1) • S + b • Matrix.vecMulVec k r := by rw [sub_smul, one_smul]; abel
  rw [heq, div_le_iff₀ hs, add_mul, div_mul_cancel₀ _ hs.ne']
  refine (norm_add_le _ _).trans_eq ?_
  rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonpos (sub_nonpos.mpr ha),
    abs_of_nonneg hb, outer_frob k r hk]
  ring

end Drift

/-- Strict lower WY entry with time-varying gates and a supplied key Gram entry. -/
def wyEntry (a b : ℕ → ℝ) (cosine : ℕ → ℕ → ℝ) (i j : ℕ) : ℝ :=
  if j < i then b i * (∏ t ∈ range (i-j), a (j+1+t)) * cosine i j else 0

/-- The age exponent includes the current decay and excludes the source decay. -/
theorem wy_entry_bound (a b : ℕ → ℝ) (cosine : ℕ → ℕ → ℝ) {A B c : ℝ} {i j : ℕ}
    (hij : j < i) (ha : ∀ t, 0 ≤ a t ∧ a t ≤ A)
    (hb : |b i| ≤ B) (hc : |cosine i j| ≤ c) :
    |wyEntry a b cosine i j| ≤ B*c*A^(i-j) := by
  have hp : (∏ t ∈ range (i-j), a (j+1+t)) ≤ A^(i-j) := by
    simpa using prod_le_prod₀ (s := range (i-j)) (fun t _ => (ha (j+1+t)).1)
      (fun t _ => (ha (j+1+t)).2)
  simp only [wyEntry, hij, ↓reduceIte, abs_mul]
  rw [abs_of_nonneg (prod_nonneg fun t _ => (ha _).1)]
  calc
    _ ≤ B * A^(i-j) * c := mul_le_mul (mul_le_mul hb hp
      (prod_nonneg fun t _ => (ha _).1) ((abs_nonneg _).trans hb)) hc
      (abs_nonneg _) (by have := (ha 0).1.trans (ha 0).2; have := (abs_nonneg _).trans hb; positivity)
    _ = _ := by ring

/-- Chunk matrix on n+1 time indices. -/
def wyMatrix (n : ℕ) (a b : ℕ → ℝ) (cosine : ℕ → ℕ → ℝ) : State (n+1) (n+1) :=
  fun i j => wyEntry a b cosine i j

section Conditioning
open scoped Matrix.Norms.Operator

/-- The actual induced infinity norm is bounded by the lag sum for a chunk of length n+1. -/
theorem wy_row_norm (n : ℕ) (a b : ℕ → ℝ) (cosine : ℕ → ℕ → ℝ) {A B c : ℝ}
    (ha : ∀ t, 0 ≤ a t ∧ a t ≤ A) (hb : ∀ i, |b i| ≤ B)
    (hc : ∀ i j, j < i → |cosine i j| ≤ c) :
    ‖wyMatrix n a b cosine‖ ≤
      B*c*A * ∑ t ∈ range n, A^t := by
  have hA := (ha 0).1.trans (ha 0).2
  have hB := (abs_nonneg _).trans (hb 0)
  have hc0 := (abs_nonneg _).trans (hc 1 0 Nat.zero_lt_one)
  have row (i : Fin (n+1)) : (∑ j : Fin (n+1), |wyEntry a b cosine i j|) ≤
      B*c*A * ∑ t ∈ range n, A^t := by
    rw [Fin.sum_univ_eq_sum_range (fun j => |wyEntry a b cosine i j|)]
    rw [← sum_subset (s₁ := range i) (range_mono i.isLt.le) (fun j _ hj => by
      simp [wyEntry, show ¬ j < i.val from fun h => hj (mem_range.mpr h)])]
    calc
      _ ≤ ∑ j ∈ range i, B*c*A * A^(i.val-1-j) := by
        apply sum_le_sum
        intro j hj
        have h := mem_range.mp hj
        have he : i.val - j = i.val-1-j+1 := by omega
        simpa [he, pow_succ, mul_assoc, mul_comm, mul_left_comm] using
          wy_entry_bound a b cosine h ha (hb i) (hc i j h)
      _ = B*c*A * ∑ j ∈ range i, A^j := by rw [← mul_sum, sum_range_reflect (fun j => A^j)]
      _ ≤ _ := mul_le_mul_of_nonneg_left (sum_le_sum_of_subset_of_nonneg
        (range_mono (Nat.le_of_lt_succ i.isLt)) (fun _ _ _ => by positivity)) (by positivity)
  let bound : ℝ≥0 := ⟨_, show 0 ≤ B*c*A * ∑ t ∈ range n, A^t by positivity⟩
  rw [Matrix.linfty_opNorm_def (wyMatrix n a b cosine)]
  apply (NNReal.coe_le_coe (r₂ := bound)).mpr (Finset.sup_le ?_)
  intro i _
  apply NNReal.coe_le_coe.mp
  change (↑(∑ j : Fin (n+1), ‖wyMatrix n a b cosine i j‖₊) : ℝ) ≤
    B*c*A * ∑ t ∈ range n, A^t
  simp only [NNReal.coe_sum, coe_nnnorm, Real.norm_eq_abs, wyMatrix]
  exact row i

/-- Closed geometric and division-free linear bounds for the same lag sum, including A=1. -/
theorem wy_dual_envelope (n : ℕ) {A B c : ℝ} (hA : 0 ≤ A) (h1 : A ≤ 1)
    (hB : 0 ≤ B) (hc : 0 ≤ c) :
    (A < 1 → B*c*A * (∑ t ∈ range n, A^t) = B*c*A*(1-A^n)/(1-A)) ∧
    B*c*A * (∑ t ∈ range n, A^t) ≤ B*c*n := by
  constructor
  · intro h
    apply (eq_div_iff (sub_pos.mpr h).ne').2
    rw [mul_assoc, geom_sum_mul_neg]
  · have hs : (∑ t ∈ range n, A^t) ≤ (n : ℝ) := by
      simpa using sum_le_sum (s := range n) (g := fun _ => (1 : ℝ))
        (fun t _ => pow_le_one₀ hA h1)
    calc
      _ ≤ (B*c*1) * n := mul_le_mul (mul_le_mul_of_nonneg_left h1 (by positivity)) hs
        (sum_nonneg fun t _ => pow_nonneg hA t) (by positivity)
      _ = _ := by ring

private lemma lower_power_zero {n : ℕ} (L : State (n+1) (n+1))
    (lower : ∀ i j, i ≤ j → L i j = 0) :
    (-L)^(n+1) = 0 := by
  have band (p : ℕ) (i j : Fin (n+1)) (h : i.val < j.val+p) : ((-L)^p) i j = 0 := by
    induction p generalizing i j with
    | zero =>
      have hne : i ≠ j := by intro he; subst j; omega
      simp [hne]
    | succ p ih =>
      rw [pow_succ, Matrix.mul_apply]
      apply sum_eq_zero
      intro k _
      by_cases hk : k ≤ j
      · simp [lower k j hk]
      · rw [ih i k (by have := Fin.lt_def.mp (lt_of_not_ge hk); omega), zero_mul]
  exact Matrix.ext fun i j => band _ i j (by have := i.isLt; omega)

/-- Finite Neumann inverse, its row-norm envelope, and the dimension-free small-norm bound. -/
theorem wy_inverse_envelope (n : ℕ) (L : State (n+1) (n+1))
    (lower : ∀ i j, i ≤ j → L i j = 0) {t : ℝ} (ht : ‖L‖ ≤ t) :
    let N := ∑ k ∈ range (n+1), (-L)^k
    (1+L)*N = 1 ∧ N*(1+L) = 1 ∧ ‖N‖ ≤ ∑ k ∈ range (n+1), t^k ∧
      (t < 1 → ‖N‖ ≤ 1/(1-t) ∧ ‖1+L‖ * ‖N‖ ≤ (1+t)/(1-t)) := by
  intro N
  have hn := lower_power_zero L lower
  have hbound : ‖N‖ ≤ ∑ k ∈ range (n+1), t^k := by
    refine (norm_sum_le _ _).trans (sum_le_sum fun k _ => ?_)
    exact (norm_pow_le _ _).trans (pow_le_pow_left₀ (norm_nonneg _) (by simpa using ht : ‖-L‖ ≤ t) k)
  refine ⟨by simpa [N, hn] using mul_neg_geom_sum (-L) (n+1),
    by simpa [N, hn] using geom_sum_mul_neg (-L) (n+1), hbound, ?_⟩
  intro ht1
  have ht0 := (norm_nonneg L).trans ht
  have hi : ‖N‖ ≤ 1/(1-t) := hbound.trans ((le_div_iff₀ (sub_pos.mpr ht1)).2 (by
    rw [geom_sum_mul_neg]; linarith [pow_nonneg ht0 (n+1)]))
  refine ⟨hi, ?_⟩
  rw [div_eq_mul_one_div]
  apply mul_le_mul _ hi (norm_nonneg _) (by linarith)
  exact (norm_add_le _ _).trans (by simpa using add_le_add_left ht (1 : ℝ))

/-- The fast geometric envelope is below 0.11 at unit coherence. At fixed decay,
the slow representative scales every row bound by 0.184 relative to a unit write. -/
theorem representative_envelopes (n : ℕ) :
    0.953*1*0.102 * (∑ t ∈ range n, (0.102 : ℝ)^t) < 0.11 ∧
    (0.184 : ℝ) * n ≤ n / 5.2 ∧ 0.953 / (0.184 : ℝ) > 5.17 := by
  rw [(wy_dual_envelope n (by norm_num : (0 : ℝ) ≤ 0.102) (by norm_num)
    (by norm_num : (0 : ℝ) ≤ 0.953) (by norm_num : (0 : ℝ) ≤ 1)).1 (by norm_num)]
  refine ⟨(div_lt_iff₀ (by norm_num)).2 (by linarith [pow_nonneg (by norm_num : (0 : ℝ) ≤ 0.102) n]),
    (le_div_iff₀ (by norm_num)).2 (by have := Nat.cast_nonneg (α := ℝ) n; linarith), by norm_num⟩

/-- Identical keys and both gates equal to one attain the linear envelope on the final row. -/
theorem coherent_row_obstruction (n : ℕ) :
    (∑ j : Fin (n+1), |wyEntry (fun _ => 1) (fun _ => 1) (fun _ _ => 1) n j|) = n := by
  rw [Fin.sum_univ_castSucc]
  simp [wyEntry]

end Conditioning
end
end MLResearch.QFNRegimeStratifiedGDNStateAndStationarity
