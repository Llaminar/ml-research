/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.MoERouterTilingAndSubspace
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Algebra.BigOperators.Intervals

/-!
# Lookahead MoE prefetch and exact superaccumulators

Router certificates compare real logits and allow arbitrary tie breaking in a top-k set.
Occupancy uses independent token trials for each expert. Transfer ledgers count payload bytes.
The arithmetic certificates use lossless slices and fixed-quantum integer contributions.
The rounding witnesses use exact rationals with the binary32 spacing and even-midpoint rule.
-/

namespace MLResearch.MoEPrefetchAndExactSuperaccumulators

open Finset
open scoped RealInnerProductSpace

variable {E : ℕ} {ι α : Type*}

/-! ## Lookahead and expert transfers -/

/-- Cauchy–Schwarz bounds the drift of one router row under a bounded displacement. -/
theorem router_row_drift {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (w x x₀ : V) {M δ : ℝ} (hw : ‖w‖ ≤ M) (hx : ‖x - x₀‖ ≤ δ) :
    |⟪w, x⟫ - ⟪w, x₀⟫| ≤ ‖w‖ * ‖x - x₀‖ ∧ ‖w‖ * ‖x - x₀‖ ≤ M * δ := by
  rw [← inner_sub_right]
  exact ⟨abs_real_inner_le_norm .., mul_le_mul hw hx (norm_nonneg _) ((norm_nonneg _).trans hw)⟩

/-- A weak top-k comparison allows every tie choice at the selection boundary. -/
def isTopK (z : Fin E → ℝ) (k : ℕ) (B : Finset (Fin E)) : Prop :=
  B.card = k ∧ ∀ i ∈ B, ∀ j ∉ B, z j ≤ z i

private theorem topk_excludes {z : Fin E → ℝ} {k : ℕ} {A B : Finset (Fin E)}
    (hA : A.card = k) (hB : isTopK z k B) {j : Fin E} (h : ∀ i ∈ A, z j < z i) : j ∉ B := by
  intro hj
  have hsub : A ⊆ B := fun i hi => by
    by_contra hn
    exact (h i hi).not_ge (hB.2 j hj i hn)
  have heq := eq_of_subset_of_card_le hsub (hB.1.trans hA.symm).le
  exact (lt_irrefl _) (h j (heq ▸ hj))

/-- A strict cross-boundary gap preserves every selected ID. -/
theorem lookahead_topk_preservation {k : ℕ} (A : Finset (Fin E)) (a z : Fin E → ℝ)
    (ε : ℝ) (hA : A.card = k) (hgap : ∀ i ∈ A, ∀ j ∉ A, 2 * ε < a i - a j)
    (herr : ∀ e, |z e - a e| ≤ ε) :
    (∀ i ∈ A, ∀ j ∉ A, z j < z i) ∧ ∀ B, isTopK z k B → B = A := by
  have beats (i) (hi : i ∈ A) (j) (hj : j ∉ A) : z j < z i := by
    linarith [(abs_le.mp (herr i)).1, (abs_le.mp (herr j)).2, hgap i hi j hj]
  refine ⟨beats, fun B hB => eq_of_subset_of_card_le (fun j hj => ?_) (hA.trans hB.1.symm).le⟩
  by_contra hn
  exact topk_excludes hA hB (fun i hi => beats i hi j hn) hj

/-- An expert strictly below the candidate threshold loses to all k witnesses. Equality is kept. -/
theorem lookahead_candidate_superset {k : ℕ} (A : Finset (Fin E)) (a z : Fin E → ℝ)
    (t ε : ℝ) (hA : A.card = k) (ht : ∀ i ∈ A, t ≤ a i) (herr : ∀ e, |z e - a e| ≤ ε) :
    (∀ j, a j < t - 2 * ε → ∀ i ∈ A, z j < z i) ∧
      ∀ B, isTopK z k B → ∀ j ∈ B, t - 2 * ε ≤ a j := by
  have loses (j) (hj : a j < t - 2 * ε) : ∀ i ∈ A, z j < z i :=
    MoERouterTilingAndSubspace.strict_topk_exclusion A z (fun e => a e - ε) (fun e => a e + ε)
      j (t - ε) (by linarith [(abs_le.mp (herr j)).2]) (by linarith)
      (fun i hi => sub_le_sub_right (ht i hi) _) (fun i _ => by linarith [(abs_le.mp (herr i)).1])
  exact ⟨loses, fun _ hB j hj => le_of_not_gt fun h => topk_excludes hA hB (loses j h) hj⟩

/-- Top-1 for scalar rows -1 and +1, with the lower ID first in a tie. -/
noncomputable def lowerIdWinner (x : ℝ) : Fin 2 := if -x < x then 1 else 0

/-- At gap twice the displacement the winner can change. From a tie, any positive radius suffices. -/
theorem router_boundary_witnesses {δ : ℝ} (hδ : 0 < δ) :
    δ - (-δ) = 2 * δ ∧ |δ - 0| = δ ∧ lowerIdWinner δ = 1 ∧ lowerIdWinner 0 = 0 ∧
      ∃ x : ℝ, 0 < |x - 0| ∧ |x - 0| < δ ∧ lowerIdWinner x ≠ lowerIdWinner 0 := by
  have hhalf : 0 < δ / 2 := by positivity
  refine ⟨by ring, by simp [hδ.le], by simp [lowerIdWinner, hδ],
    by simp [lowerIdWinner], δ / 2, ?_⟩
  simp [lowerIdWinner, abs_of_pos hhalf, hhalf, show δ / 2 < δ by linarith]

/-- A unit vector in the common router nullspace allows displacements of every prescribed norm. -/
theorem router_nullspace_obstruction {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (w : Fin E → V) (x u : V) (hu : ‖u‖ = 1) (horth : ∀ e, ⟪w e, u⟫ = 0)
    {R : ℝ} (hR : 0 ≤ R) : ∃ y, ‖y - x‖ = R ∧ ∀ e, ⟪w e, y⟫ = ⟪w e, x⟫ := by
  exact ⟨x + R • u, by simp [norm_smul, hu, Real.norm_eq_abs, abs_of_nonneg hR],
    fun e => by simp [inner_add_right, real_inner_smul_right, horth]⟩

/-- Feasible counts are precisely the initial interval ending at the capped bandwidth floor.
The setup model uses the nonnegative time remaining after the one-off latency. -/
theorem hidden_expert_count {D v W L lam : ℝ} (hD : 0 < D) (hv : 0 < v)
    (hW : 0 ≤ W) (hlam : 0 ≤ lam) (m n : ℕ) :
    ((n : ℝ) * D ≤ W * v ↔ n ≤ ⌊W * v / D⌋₊) ∧
    (n ≤ m ∧ (n : ℝ) * D ≤ W * v ↔ n ≤ min m ⌊W * v / D⌋₊) ∧
    (n ≤ m ∧ (n : ℝ) * (lam + D / v) ≤ max (W - L) 0 ↔
      n ≤ min m ⌊max (W - L) 0 / (lam + D / v)⌋₊) := by
  have hcost : 0 < lam + D / v := by positivity
  have hw' : 0 ≤ max (W - L) 0 := le_max_right ..
  have base : (n : ℝ) * D ≤ W * v ↔ n ≤ ⌊W * v / D⌋₊ := by
    rw [Nat.le_floor_iff (by positivity), le_div_iff₀ hD]
  refine ⟨base, by rw [le_min_iff, base], ?_⟩
  rw [le_min_iff, Nat.le_floor_iff (div_nonneg hw' hcost.le), le_div_iff₀ hcost]

/-- Of the 48 QFN layers, 43 use Q4_K/Q5_1, four use Q4_K/Q8_0, and one uses Q5_K/Q8_0.
Each expert has two gate/up matrices and one down matrix. V3 uses FP8 weights with FP32
block scales. V4-Flash packs FP4 weights with one scale byte per 32 weights. -/
theorem native_expert_bytes :
    let weights := 2560 * 640
    let blocks := fun (size bytes : ℕ) => weights / size * bytes
    43 + 4 + 1 = (48 : ℕ) ∧
    2 * blocks 256 144 + blocks 32 24 = 3072000 ∧
    2 * blocks 256 144 + blocks 32 34 = 3584000 ∧
    2 * blocks 256 176 + blocks 32 34 = 3993600 ∧
    3 * 7168 * 2048 = (44040192 : ℕ) ∧
    44040192 + 3 * (7168 / 128) * (2048 / 128) * 4 = (44050944 : ℕ) ∧
    3 * 4096 * 2048 / 2 + 3 * 4096 * 2048 / 32 = (13369344 : ℕ) := by decide

/-! ## Batch occupancy and cache hits -/

/-- Expected number of distinct experts in B independent token trials with inclusion marginals p. -/
noncomputable def expectedOccupancy (p : Fin E → ℝ) (B : ℕ) : ℝ :=
  ∑ e, (1 - (1 - p e) ^ B)

private theorem occupancy_step (p : Fin E → ℝ) (B : ℕ) :
    expectedOccupancy p (B + 1) - expectedOccupancy p B = ∑ e, p e * (1 - p e) ^ B := by
  rw [expectedOccupancy, expectedOccupancy, ← sum_sub_distrib]
  exact sum_congr rfl fun i _ => by rw [pow_succ]; ring

/-- Occupancy is bounded by both the expert population and the expected total route count. -/
theorem occupancy_upper_bound (p : Fin E → ℝ) (hp : ∀ e, p e ∈ Set.Icc 0 1) (B : ℕ) :
    expectedOccupancy p B ≤ min (E : ℝ) (B * ∑ e, p e) := by
  refine le_min ?_ ?_
  · calc
      _ ≤ ∑ _ : Fin E, (1 : ℝ) := sum_le_sum fun i _ =>
        sub_le_self _ (pow_nonneg (sub_nonneg.mpr (hp i).2) _)
      _ = _ := by simp
  · induction B with
    | zero => simp [expectedOccupancy]
    | succ B ih =>
      have step := occupancy_step p B
      have hle : (∑ e, p e * (1 - p e) ^ B) ≤ ∑ e, p e := sum_le_sum fun i _ =>
        mul_le_of_le_one_right (hp i).1 (pow_le_one₀ (sub_nonneg.mpr (hp i).2)
          (sub_le_self _ (hp i).1))
      rw [Nat.cast_succ, add_mul, one_mul]
      linarith

/-- Each new token contributes its expected number of previously unseen experts. -/
theorem occupancy_first_difference (p : Fin E → ℝ) (hp : ∀ e, p e ∈ Set.Icc 0 1) (B : ℕ) :
    expectedOccupancy p (B + 1) - expectedOccupancy p B = ∑ e, p e * (1 - p e) ^ B ∧
      0 ≤ ∑ e, p e * (1 - p e) ^ B ∧ Monotone (expectedOccupancy p) := by
  have nonneg (n : ℕ) : 0 ≤ ∑ e, p e * (1 - p e) ^ n :=
    sum_nonneg fun i _ => mul_nonneg (hp i).1 (pow_nonneg (sub_nonneg.mpr (hp i).2) _)
  refine ⟨occupancy_step .., nonneg B, monotone_nat_of_le_succ fun n => sub_nonneg.mp ?_⟩
  rw [occupancy_step]
  exact nonneg n

/-- At positive batch sizes strict concavity requires an interior marginal.
At batch size zero a deterministic inclusion also gives strictly negative curvature. -/
theorem occupancy_second_difference (p : Fin E → ℝ) (hp : ∀ e, p e ∈ Set.Icc 0 1) (B : ℕ) :
    let U := expectedOccupancy p
    let d := (U (B + 2) - U (B + 1)) - (U (B + 1) - U B)
    d = -∑ e, p e ^ 2 * (1 - p e) ^ B ∧ d ≤ 0 ∧
      (d < 0 ↔ ∃ e, 0 < p e ∧ (B = 0 ∨ p e < 1)) := by
  intro U d
  have hterm (i : Fin E) : 0 ≤ p i ^ 2 * (1 - p i) ^ B :=
    mul_nonneg (sq_nonneg _) (pow_nonneg (sub_nonneg.mpr (hp i).2) _)
  have hdiff : d = -∑ e, p e ^ 2 * (1 - p e) ^ B := by
    dsimp only [d, U]
    rw [occupancy_step, occupancy_step, ← sum_sub_distrib, ← sum_neg_distrib]
    exact sum_congr rfl fun i _ => by rw [pow_succ]; ring
  refine ⟨hdiff, hdiff.trans_le (neg_nonpos.mpr (sum_nonneg fun i _ => hterm i)), ?_⟩
  rw [hdiff, neg_lt_zero, sum_pos_iff_of_nonneg (fun i _ => hterm i)]
  simp only [mem_univ, true_and]
  apply exists_congr
  intro i
  have ha := (hp i).1
  have hb := (hp i).2
  have hs : 0 < p i ^ 2 ↔ 0 < p i := (sq_pos_iff).trans ha.lt_iff_ne'.symm
  by_cases hz : B = 0
  · simp [hz, hs]
  · by_cases hi : p i = 1
    · simp [hi, hz]
    · have hpos : 0 < (1 - p i) ^ B := pow_pos (by linarith [lt_of_le_of_ne hb hi]) _
      rw [mul_pos_iff_of_pos_right hpos]
      simp [hz, lt_of_le_of_ne hb hi, hs]

/-- A deterministic set of routes uses exactly its cardinality at every positive batch size. -/
theorem deterministic_occupancy (S : Finset (Fin E)) {B : ℕ} (hB : 0 < B) :
    expectedOccupancy (fun e => if e ∈ S then 1 else 0) B = S.card := by
  classical
  simp [expectedOccupancy, apply_ite, zero_pow hB.ne']

/-- Equal-size cache exchange, with weak comparisons and ties on either side. -/
theorem static_cache_exchange (p : Fin E → ℝ) (S T : Finset (Fin E)) (hc : S.card = T.card)
    (h : ∀ i ∈ S \ T, ∀ j ∈ T \ S, p j ≤ p i) : ∑ j ∈ T, p j ≤ ∑ i ∈ S, p i := by
  classical
  have hcard : (S \ T).card = (T \ S).card := by rw [card_sdiff, card_sdiff, hc, inter_comm]
  rw [← sum_inter_add_sum_sdiff T S, ← sum_inter_add_sum_sdiff S T, inter_comm T S]
  apply add_le_add_right
  by_cases hn : (S \ T).Nonempty
  · obtain ⟨i, hi, hmin⟩ := exists_min_image (S \ T) p hn
    calc
      _ ≤ ∑ _j ∈ T \ S, p i := sum_le_sum fun j hj => h i hi j hj
      _ = ∑ _j ∈ S \ T, p i := by simp [hcard]
      _ ≤ _ := sum_le_sum fun j hj => hmin j hj
  · have hs := not_nonempty_iff_eq_empty.mp hn
    have ht : T \ S = ∅ := card_eq_zero.mp (by simpa [hs] using hcard.symm)
    simp [hs, ht]

/-- Simulate the two capacity-32 caches on an access trace. The list is in most-recent-first
order. The result contains the final LRU list, static hits on IDs below 32, and LRU hits. -/
def cacheSweep : List ℕ → List ℕ → List ℕ × ℕ × ℕ
  | [], cache => (cache, 0, 0)
  | i :: rest, cache =>
    let r := cacheSweep rest ((i :: cache.erase i).take 32)
    (r.1, (if i < 32 then 1 else 0) + r.2.1, (if i ∈ cache then 1 else 0) + r.2.2)

/-- A phase cycles through consecutive IDs for exactly the given number of accesses (positive width). -/
def cyclingPhase (base width accesses : ℕ) : List ℕ :=
  let block := (List.range width).map (base + ·)
  (List.replicate (accesses / width) block).flatten ++ block.take (accesses % width)

private theorem cache_sweep_append (xs ys c : List ℕ) :
    cacheSweep (xs ++ ys) c =
      let a := cacheSweep xs c
      let b := cacheSweep ys a.1
      (b.1, a.2.1 + b.2.1, a.2.2 + b.2.2) := by
  induction xs generalizing c with
  | nil => simp [cacheSweep]
  | cons i xs ih => simp [cacheSweep, ih, Nat.add_assoc]

private theorem steady_cycles (block tail c : List ℕ) (hits n : ℕ)
    (h : cacheSweep block c = (c, 0, hits)) :
    cacheSweep ((List.replicate n block).flatten ++ tail) c =
      let r := cacheSweep tail c
      (r.1, r.2.1, n * hits + r.2.2) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.replicate_succ, List.flatten_cons, List.append_assoc, cache_sweep_append]
    simp [h, ih, Nat.succ_mul, Nat.add_assoc, Nat.add_comm]

private theorem phase_hits (base width n tail hits : ℕ) (cold warm last : List ℕ)
    (hdiv : 10000 / width = n + 1) (hmod : 10000 % width = tail)
    (first : cacheSweep ((List.range width).map (base + ·)) cold = (warm, 0, 0))
    (steady : cacheSweep ((List.range width).map (base + ·)) warm = (warm, 0, hits))
    (lastHits : ℕ)
    (finish : cacheSweep (((List.range width).map (base + ·)).take tail) warm =
      (last, 0, lastHits)) :
    cacheSweep (cyclingPhase base width 10000) cold = (last, 0, n * hits + lastHits) := by
  rw [cyclingPhase, hdiv, hmod, List.replicate_succ, List.flatten_cons, List.append_assoc,
    cache_sweep_append]
  simp [first, steady_cycles _ _ _ _ _ steady, finish]

/-- Four alternating phases and one 33-cycle, evaluated from cold LRU state.
A full round restores the same recency order, so the proof can count whole rounds together. -/
theorem lru_phase_and_thrashing :
    let a := cyclingPhase 32 32 10000
    let b := cyclingPhase 64 32 10000
    let thrash := cyclingPhase 32 33 10000
    (a ++ (b ++ (a ++ b))).length = 40000 ∧
      (cacheSweep (a ++ (b ++ (a ++ b))) []).2 = (0, 39872) ∧
      100 * (39872 / 40000 : ℚ) = 99.68 ∧ thrash.length = 10000 ∧
      (cacheSweep thrash []).2.2 = 0 := by
  let block (base width : ℕ) := (List.range width).map (base + ·)
  let last (base : ℕ) := ((block base 32).take 16).reverse ++ ((block base 32).drop 16).reverse
  have a₀ := phase_hits 32 32 311 16 32 [] (block 32 32).reverse (last 32)
    (by decide) (by decide) (by decide) (by decide) 16 (by decide)
  have a₁ := phase_hits 32 32 311 16 32 (last 64) (block 32 32).reverse (last 32)
    (by decide) (by decide) (by decide) (by decide) 16 (by decide)
  have b := phase_hits 64 32 311 16 32 (last 32) (block 64 32).reverse (last 64)
    (by decide) (by decide) (by decide) (by decide) 16 (by decide)
  let warm := (block 32 33).reverse.take 32
  have t := phase_hits 32 33 302 1 0 [] warm (32 :: warm.take 31)
    (by decide) (by decide) (by decide) (by decide) 0 (by decide)
  dsimp only
  refine ⟨?_, ?_, by norm_num, ?_, by rw [t]⟩
  · simp only [cyclingPhase, List.length_append, List.length_flatten, List.map_replicate,
      List.length_map, List.length_range, List.sum_replicate_nat, List.length_take]
    decide
  · simp only [cache_sweep_append, a₀, a₁, b]
  · simp only [cyclingPhase, List.length_append, List.length_flatten, List.map_replicate,
      List.length_map, List.length_range, List.sum_replicate_nat, List.length_take]
    decide

/-- Local return payload ratio and the audited prefill and per-GPU collective operands. -/
theorem local_return_ledger (r H : ℕ) (hH : 0 < H) :
    r * (4 * H) / (4 * H) = r ∧ 10 * (4 * 2560) / (4 * 2560) = (10 : ℕ) ∧
      168257 * 10240 = (1722951680 : ℕ) ∧ 24 * 102400 = (2457600 : ℕ) := by
  exact ⟨Nat.mul_div_cancel _ (by positivity), by decide, by decide, by decide⟩

/-- Nearest integer on the rational grid, resolving exact midpoints toward the even integer. -/
def nearestEven (x : ℚ) : ℤ :=
  let k := x.floor
  let twice := 2 * (x - k)
  if twice < 1 ∨ (twice = 1 ∧ k % 2 = 0) then k else k + 1

/-- Round a rational to binary32 precision on the finite range used here. The difference
of numerator and denominator bit positions overestimates the nonzero input's binade exponent by
at most one. The minimum spacing implements gradual underflow. Overflow is outside this model. -/
def roundBinary32 (x : ℚ) : ℚ :=
  let guess : ℤ := (x.num.natAbs.log2 : ℤ) - x.den.log2
  let exponent := if |x| < (2 : ℚ) ^ guess then guess - 1 else guess
  let ulp : ℚ := 2 ^ max (-149 : ℤ) (exponent - 23)
  ulp * nearestEven (x / ulp)

/-- At the first binade of spacing two, the odd integer is a midpoint. Regrouping changes the fold. -/
theorem binary32_canonical_fold_conflict :
    let h : ℚ := 2 ^ 24
    let fl := roundBinary32
    fl (h + 1) = h ∧ fl (fl (h + 1) - h) = 0 ∧ fl (fl (h - h) + 1) = 1 ∧
      fl (fl (h + 1) - h) ≠ fl (fl (h - h) + 1) := by decide +kernel

/-! ## Ozaki slices, integer headroom and triangular truncation -/

/-- Slice expansion and K summation commute over any commutative semiring. -/
theorem ozaki_slice_identity {R : Type*} [CommSemiring R] {K S T : ℕ}
    (a : Fin S → Fin K → R) (b : Fin T → Fin K → R) :
    ∑ k, (∑ s, a s k) * (∑ t, b t k) = ∑ s, ∑ t, ∑ k, a s k * b t k := by
  simp_rw [sum_mul, mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_comm

/-- The bound applies to every node of a summation tree through its subset of leaves. -/
theorem integer_partial_sum_bound (I : Finset ι) (m n : ι → ℤ) (DA DB : ℤ)
    (h : ∀ k ∈ I, |m k| ≤ DA ∧ |n k| ≤ DB) :
    |∑ k ∈ I, m k * n k| ≤ I.card * DA * DB := by
  calc
    _ ≤ ∑ k ∈ I, |m k * n k| := abs_sum_le_sum_abs ..
    _ ≤ ∑ _k ∈ I, DA * DB := sum_le_sum fun k hk => by
      rw [abs_mul]
      exact mul_le_mul (h k hk).1 (h k hk).2 (abs_nonneg _) ((abs_nonneg _).trans (h k hk).1)
    _ = _ := by simp [mul_assoc]

/-- Last safe symmetric and full-signed INT8 chunk lengths in signed INT32. -/
theorem int8_accumulator_cutoffs :
    133144 * 127 ^ 2 = (2147479576 : ℕ) ∧
    133144 * 127 ^ 2 ≤ (2 ^ 31 - 1 : ℕ) ∧ (2 ^ 31 - 1 : ℕ) < 133145 * 127 ^ 2 ∧
    131071 * 128 ^ 2 ≤ (2 ^ 31 - 1 : ℕ) ∧ (2 ^ 31 - 1 : ℕ) < 131072 * 128 ^ 2 := by decide

/-- Exact FP32 integer budgets distinguish centered digits from ten magnitude bits. -/
theorem fp32_digit_cutoffs :
    64 * 255 ^ 2 = (4161600 : ℕ) ∧ 4161600 < (2 ^ 24 : ℕ) ∧
    64 * 511 ^ 2 = (16711744 : ℕ) ∧ 16711744 < (2 ^ 24 : ℕ) ∧
    64 * 512 ^ 2 = (2 ^ 24 : ℕ) ∧ 17 * 1023 ^ 2 = (17790993 : ℕ) ∧
    (2 ^ 24 : ℕ) < 17790993 ∧ roundBinary32 17790993 = 17790992 := by decide +kernel

/-- All ordered pairs of slice indices, numbered from the most significant slice. -/
def sliceSquare (S : ℕ) : Finset (ℕ × ℕ) := range S ×ˢ range S

private theorem slice_fiber_card (S d : ℕ) (P : ℕ → Prop) [DecidablePred P] (hd : P d) :
    (((sliceSquare S).filter (fun p => P (p.1 + p.2))).filter (fun p => p.1 + p.2 = d)).card =
      min S (d + 1) - (d + 1 - S) := by
  rw [← Nat.card_Ico]
  apply card_bij (fun p _ => p.1)
  · rintro ⟨s,t⟩ hp
    simp [sliceSquare] at hp
    simp [mem_Ico]
    omega
  · rintro ⟨s,t⟩ h ⟨s',t'⟩ h' heq
    simp only [mem_filter] at h h'
    dsimp at heq h h'
    congr 1
    omega
  · intro s hs
    simp only [mem_Ico, lt_min_iff] at hs
    have hsum : s + (d - s) = d := by omega
    refine ⟨(s, d - s), ?_, rfl⟩
    simp [sliceSquare, hsum, hd, hs.2.1, show d - s < S by omega]

/-- The triangular selection and the full square have these exact counts, including S = 0. -/
theorem triangular_slice_counts (S : ℕ) :
    (sliceSquare S).card = S ^ 2 ∧
      ((sliceSquare S).filter (fun p => p.1 + p.2 < S)).card = S * (S + 1) / 2 := by
  refine ⟨by simp [sliceSquare, sq], ?_⟩
  rw [card_eq_sum_card_fiberwise (f := fun p : ℕ × ℕ => p.1 + p.2)
    (t := range S) (fun p hp => mem_range.mpr (mem_filter.mp hp).2)]
  calc
    _ = ∑ d ∈ range S, (d + 1) := sum_congr rfl fun d hd => by
      have h := mem_range.mp hd
      rw [slice_fiber_card S d (· < S) h]
      omega
    _ = ∑ d ∈ range (S + 1), d := by rw [sum_range_succ', add_zero]
    _ = _ := by rw [sum_range_id]; simp [Nat.mul_comm]

/-- The full-minus-triangular residual is bounded by the exact multiplicity of each
omitted diagonal times its binary scale and the uniform integer-dot budget. -/
theorem triangular_truncation_bound (S b : ℕ) (e f : ℤ) (I : Finset ι)
    (m n : ℕ → ι → ℤ) (DA DB : ℤ)
    (hm : ∀ s < S, ∀ k ∈ I, |m s k| ≤ DA) (hn : ∀ t < S, ∀ k ∈ I, |n t k| ≤ DB) :
    let weight (d : ℕ) := (2 : ℝ) ^ (e + f - ((d + 2) * b : ℕ))
    let term (p : ℕ × ℕ) := weight (p.1 + p.2) * ((∑ k ∈ I, m p.1 k * n p.2 k : ℤ) : ℝ)
    |(∑ p ∈ sliceSquare S, term p) - ∑ p ∈ (sliceSquare S).filter (fun p => p.1 + p.2 < S),
      term p| ≤ (I.card * (DA : ℝ) * DB) *
        ∑ d ∈ Ico S (2 * S - 1), ((2 * S - 1 - d : ℕ) : ℝ) * weight d := by
  intro weight term
  let omitted := (sliceSquare S).filter (fun p => S ≤ p.1 + p.2)
  let diag (p : ℕ × ℕ) := p.1 + p.2
  have split := sum_filter_add_sum_filter_not (sliceSquare S) (fun p => p.1 + p.2 < S) term
  simp only [not_lt] at split
  have maps (p) (hp : p ∈ omitted) : diag p ∈ Ico S (2 * S - 1) := by
    simp [omitted, sliceSquare, diag] at hp ⊢
    omega
  have groupWeights : (∑ p ∈ omitted, weight (diag p)) =
      ∑ d ∈ Ico S (2 * S - 1), ((2 * S - 1 - d : ℕ) : ℝ) * weight d := by
    rw [← sum_fiberwise_of_maps_to maps]
    refine sum_congr rfl fun d hd => ?_
    have hcard := slice_fiber_card S d (S ≤ ·) (mem_Ico.mp hd).1
    have heq : min S (d + 1) - (d + 1 - S) = 2 * S - 1 - d := by
      have := mem_Ico.mp hd
      omega
    calc
      _ = ∑ _p ∈ omitted.filter (fun p => diag p = d), weight d :=
        sum_congr rfl fun _ hp => congrArg weight (mem_filter.mp hp).2
      _ = _ := by simp [omitted, diag, hcard, heq]
  rw [← split, add_sub_cancel_left]
  calc
    _ ≤ ∑ p ∈ omitted, |term p| := abs_sum_le_sum_abs ..
    _ ≤ ∑ p ∈ omitted, (I.card * (DA : ℝ) * DB) * weight (diag p) := sum_le_sum fun p hp => by
      have hst := mem_product.mp (mem_filter.mp hp).1
      have hdot := integer_partial_sum_bound I (m p.1) (n p.2) DA DB
        (fun k hk => ⟨hm _ (mem_range.mp hst.1) k hk, hn _ (mem_range.mp hst.2) k hk⟩)
      have hw : 0 ≤ weight (diag p) := by dsimp [weight]; positivity
      change |weight (diag p) * _| ≤ _
      rw [abs_mul, abs_of_nonneg hw, mul_comm]
      exact mul_le_mul_of_nonneg_right (by exact_mod_cast hdot) hw
    _ = _ := by rw [← mul_sum, groupWeights]

/-- In a two-term dot product the retained slice pairs cancel. The omitted low-by-low
product accounts for the entire exact result. -/
theorem triangular_cancellation_witness :
    let u : ℚ := 1 / 2 ^ 16
    let a : Fin 3 → Fin 2 → ℚ := ![![1, -1], ![0, 0], ![u, -2 * u]]
    let b : Fin 3 → Fin 2 → ℚ := ![![1, 1], ![0, 0], ![u, 0]]
    let pair (s t : Fin 3) := ∑ k, a s k * b t k
    (1 + u) * (1 + u) - (1 + 1 / 2 ^ 15) = (1 / 2 ^ 32 : ℚ) ∧
      (∑ s, ∑ t, pair s t) = 1 / 2 ^ 32 ∧ (∑ s, ∑ t, if s.val + t.val < 3 then pair s t else 0) = 0 ∧
      pair 2 2 = 1 / 2 ^ 32 ∧ (1 / 2 ^ 32 : ℚ) ≠ 0 := by
  norm_num [Fin.sum_univ_succ]

/-- Lowest occupied bit coverage and the least possible nonnegative slice count. -/
theorem lossless_slice_count (h l : ℤ) (S b : ℕ) (hb : 0 < b) :
    (h - (S : ℤ) * b ≤ l ↔ h - l ≤ (S : ℤ) * b) ∧
    (h - l ≤ (S : ℤ) * b ↔ ⌈((h - l : ℤ) : ℚ) / b⌉₊ ≤ S) := by
  refine ⟨by omega, ?_⟩
  rw [Nat.ceil_le, div_le_iff₀ (by exact_mod_cast hb)]
  exact_mod_cast Iff.rfl

/-- The rounded binary32 small value has an odd numerator at bit -43. Its truncation to
the three-slice grid is zero. Eight slices reach the occupied bit. -/
theorem wide_range_drop :
    2 ^ 19 ≤ (10 ^ 6 : ℕ) ∧ (10 ^ 6 : ℕ) < 2 ^ 20 ∧
    roundBinary32 (1 / 10 ^ 6) = 8796093 / 2 ^ 43 ∧ 8796093 % 2 = (1 : ℕ) ∧
    (20 : ℤ) - 3 * 8 = -4 ∧ (-43 : ℤ) < -4 ∧
    ⌊(8796093 / 2 ^ 43 : ℚ) / (2 : ℚ) ^ (-4 : ℤ)⌋ = 0 ∧
    ⌈((20 - (-43)) / 8 : ℚ)⌉₊ = 8 := by decide +kernel

/-! ## Exact fixed-quantum sums and two-float arithmetic -/

/-- Disjoint splits and permutations preserve the integer sum. Any finite family of chunks
covering each index exactly once gives the same final rounded result as the original terms. -/
theorem superaccumulator_invariance [Fintype ι] [DecidableEq ι] (x : ι → α) (Φ : α → ℤ) (q : ℝ) :
    (∀ A B : Finset ι, Disjoint A B →
      (∑ i ∈ A ∪ B, Φ (x i)) = (∑ i ∈ A, Φ (x i)) + ∑ i ∈ B, Φ (x i)) ∧
    (∀ π : Equiv.Perm ι, (∑ i, Φ (x (π i))) = ∑ i, Φ (x i)) ∧
    q * ((∑ i, Φ (x i) : ℤ) : ℝ) = ∑ i, q * Φ (x i) ∧
    ∀ {β : Type*} (round : ℝ → β) (value : α → ℝ), (∀ i, q * Φ (x i) = value (x i)) →
      (∀ π : Equiv.Perm ι, round (q * ((∑ i, Φ (x (π i)) : ℤ) : ℝ)) = round (∑ i, value (x i))) ∧
      ∀ {κ : Type*} (chunks : Finset κ) (part : κ → Finset ι), (chunks : Set κ).PairwiseDisjoint part →
        chunks.biUnion part = univ →
        round (q * ((∑ c ∈ chunks, ∑ i ∈ part c, Φ (x i) : ℤ) : ℝ)) = round (∑ i, value (x i)) := by
  have perm (π : Equiv.Perm ι) := Equiv.sum_comp π (fun i => Φ (x i))
  have decode : q * ((∑ i, Φ (x i) : ℤ) : ℝ) = ∑ i, q * Φ (x i) := by rw [Int.cast_sum, mul_sum]
  refine ⟨fun _ _ h => sum_union h, perm, decode, ?_⟩
  intro β round value hgrid
  refine ⟨fun π => by rw [perm π, decode]; simp only [hgrid], ?_⟩
  intro κ chunks part hd cover
  rw [← sum_biUnion hd, cover, decode]
  simp only [hgrid]

/-- Every subset fits the symmetric signed budget when its worst positive total fits.
The all-maximum input attains the budget, giving necessity for a uniform guarantee. -/
theorem signed_accumulator_capacity (I : Finset ι) (x : ι → α) (Φ : α → ℤ) (M : ℕ)
    (W : ℕ+) (h : ∀ i ∈ I, |Φ (x i)| ≤ M) :
    let limit : ℕ := 2 ^ ((W : ℕ) - 1)
    |∑ i ∈ I, Φ (x i)| ≤ (I.card * M : ℕ) ∧
    (I.card * M ≤ limit - 1 ↔ I.card * M < limit) ∧
    ((∀ f : ι → ℤ, (∀ i ∈ I, |f i| ≤ M) → (∑ i ∈ I, f i) ∈ Set.Icc (-(limit : ℤ)) (limit - 1)) ↔
      I.card * M < limit) := by
  intro limit
  have bound (f : ι → ℤ) (hf : ∀ i ∈ I, |f i| ≤ M) : |∑ i ∈ I, f i| ≤ (I.card * M : ℕ) := calc
    _ ≤ ∑ i ∈ I, |f i| := abs_sum_le_sum_abs ..
    _ ≤ ∑ _i ∈ I, (M : ℤ) := sum_le_sum hf
    _ = _ := by simp
  have hpow : 0 < limit := by dsimp [limit]; positivity
  refine ⟨bound _ h, by omega, ?_⟩
  constructor
  · intro all
    have atMax := (all (fun _ => (M : ℤ)) (by simp)).2
    simp only [sum_const, nsmul_eq_mul] at atMax
    exact_mod_cast (show (I.card : ℤ) * M < limit by omega)
  · intro fit f hf
    have mag := (bound f hf).trans_lt (show ((I.card * M : ℕ) : ℤ) < limit by exact_mod_cast fit)
    obtain ⟨lo, hi⟩ := abs_lt.mp mag
    exact ⟨lo.le, by omega⟩

/-- Scale the largest FP16, BF16 and windowed FP32 terms by their respective quanta.
One, five and two 64-bit words give the stated maximum counts. The BF16 boundary needs 321 bits. -/
theorem ieee_accumulator_capacities :
    let fp16 : ℕ := 2047 * 2 ^ 29
    let bf16 : ℕ := 255 * 2 ^ 253
    let fp32 : ℕ := 2 ^ 63
    65504 / (2 : ℚ) ^ (-24 : ℤ) = fp16 ∧
    (255 * 2 ^ 120) / (2 : ℚ) ^ (-133 : ℤ) = bf16 ∧
    2 ^ 16 / (2 : ℚ) ^ (-47 : ℤ) = fp32 ∧
    (2 ^ (64 - 1) - 1) / fp16 = 8392706 ∧ 2 ^ 23 ≤ (8392706 : ℕ) ∧
    (2 ^ (5 * 64 - 1) - 1) / bf16 = 289360691352306692 ∧
    2 ^ 58 * bf16 ≤ 2 ^ 319 - 1 ∧ 2 ^ 319 - 1 < 2 ^ 59 * bf16 ∧
    2 ^ 59 * bf16 ≤ 2 ^ 320 - 1 ∧ (2 ^ (2 * 64 - 1) - 1) / fp32 = 2 ^ 64 - 1 := by decide +kernel

/-- A 128-bit subtotal first saves payload at five routes on one shard.
Four nonempty shards pay for four subtotals. -/
theorem superaccumulator_wire_crossover (r : ℕ) :
    16 * 2560 = (40960 : ℕ) ∧ 4 * 2560 = (10240 : ℕ) ∧
    (r * 10240 = 40960 ↔ r = 4) ∧ (40960 < r * 10240 ↔ 5 ≤ r) ∧
    (10 * 10240 / 40960 : ℚ) = 2.5 ∧
    (3 + 3 + 2 + 2) * 10240 = (102400 : ℕ) ∧ 4 * 40960 = (163840 : ℕ) ∧
    (102400 : ℕ) < 163840 := by
  exact ⟨by decide, by decide, by omega, by omega, by norm_num, by decide, by decide, by decide⟩

/-- The real reconstruction identity given TwoSum's exact intermediate split and residual. -/
theorem two_sum_identity (a b s u v e : ℝ) (hs : u + v = s) (he : e = (a - u) + (b - v)) :
    s + e = a + b := by linarith

/-- Compress an exact sum into a binary32 high component and a binary32 residual. -/
def twoFloatAdd (x y : ℚ × ℚ) : ℚ × ℚ :=
  let total := (x.1 + x.2) + (y.1 + y.2)
  let hi := roundBinary32 total
  (hi, roundBinary32 (total - hi))

/-- Even exact summation followed by two-float compression has order-dependent output.
The low part of the middle sum lies at an even midpoint on the grid of spacing 2⁻⁴⁹. -/
theorem two_float_associativity_failure :
    let x : ℚ × ℚ := (1, 1 / 2 ^ 25)
    let y : ℚ × ℚ := (-1, -(1 / 2 ^ 25))
    let z : ℚ × ℚ := (1 / 2 ^ 50, 0)
    (y.2 + z.1) / (1 / 2 ^ 49) = -(2 ^ 24) + 1 / 2 ∧
    roundBinary32 (y.2 + z.1) = y.2 ∧ twoFloatAdd y z = y ∧
    twoFloatAdd (twoFloatAdd x y) z = z ∧ twoFloatAdd x (twoFloatAdd y z) = (0, 0) ∧
    twoFloatAdd (twoFloatAdd x y) z ≠ twoFloatAdd x (twoFloatAdd y z) := by decide +kernel

end MLResearch.MoEPrefetchAndExactSuperaccumulators
