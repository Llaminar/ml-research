/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import Mathlib.Data.Rat.Floor
import Mathlib.Algebra.Ring.GeomSum
import MLResearch.QFNTiledIndexerFusionAndCoalescing

/-! # Ambiguity masks after a common screen
Row (t,j) has chronological ordinal t*b+j. A read means a native record staged once
per refinement group. A work unit evaluates one four-head row/pool score.
-/

namespace MLResearch.QFNCrossRowAmbiguityAndSubTileSchedule

open Finset

/-- Per-subtile and per-row ambiguity pool ID sets for `g` groups of `b` rows. -/
abbrev Masks (g b : ℕ) := Fin g → Fin b → Finset ℕ

variable {g b : ℕ}

/-- Union of ambiguous pool IDs across all `b` rows in sub-tile `t`. -/
def tile (A : Masks g b) (t : Fin g) := univ.biUnion (A t)

/-- Whole-tile union of ambiguous pool IDs across all `g * b` rows. -/
def whole (A : Masks g b) := univ.biUnion (tile A)

/-- Sum of distinct FP32 pool reads across all `g` sub-tiles. -/
def reads (A : Masks g b) := ∑ t, (tile A t).card

/-- Total ambiguous row/pool incidences across all `g * b` rows. -/
def pairs (A : Masks g b) := ∑ t, ∑ j, (A t j).card

/-- Number of rows in the tile for which pool `p` is ambiguous. -/
def multiplicity (A : Masks g b) (p : ℕ) :=
  ∑ t, (univ.filter fun j => p ∈ A t j).card

private theorem row_sub (A : Masks g b) (t : Fin g) (j : Fin b) : A t j ⊆ tile A t :=
  subset_biUnion_of_mem _ (mem_univ j)

private theorem tile_sub (A : Masks g b) (t : Fin g) : tile A t ⊆ whole A :=
  subset_biUnion_of_mem _ (mem_univ t)

/-- Endpoints are the single whole-tile load and the separate row loads. -/
theorem hbm_chain (A : Masks g b) :
    (whole A).card ≤ reads A ∧ reads A ≤ pairs A :=
  ⟨card_biUnion_le, sum_le_sum fun _ _ => card_biUnion_le⟩

/-- Count the dispatched Cartesian products for the two dense schedules. -/
theorem dense_work (A : Masks g b) :
    (∑ t, ((univ : Finset (Fin b)) ×ˢ tile A t).card) = b * reads A ∧
    ((univ : Finset (Fin g × Fin b)) ×ˢ whole A).card = g*b*(whole A).card := by
  simp [reads, mul_sum]

/-- Positive-width splitting saves arithmetic iff some sub-tile misses a union ID. -/
theorem strict_split (A : Masks g b) (hb : 0 < b) :
    (b * reads A < g*b*(whole A).card ↔ reads A < g*(whole A).card) ∧
    (reads A < g*(whole A).card ↔ ∃ t, tile A t ≠ whole A) := by
  constructor
  · rw [mul_comm g b, mul_assoc, Nat.mul_lt_mul_left hb]
  constructor
  · contrapose!
    intro h
    simp [reads, h]
  · rintro ⟨t, ht⟩
    have hlt : (tile A t).card < (whole A).card :=
      lt_of_not_ge fun h => ht (eq_of_subset_of_card_le (tile_sub A t) h)
    simpa [reads] using sum_lt_sum (s := univ)
      (fun s _ => card_le_card (tile_sub A s)) ⟨t, mem_univ t, hlt⟩

/-- The factor g is attained when sub-tiles have disjoint supports. -/
theorem disjoint_speedup (A : Masks g b)
    (hd : (Set.univ : Set (Fin g)).PairwiseDisjoint (tile A)) :
    reads A = (whole A).card ∧ g*b*(whole A).card = g*(b*reads A) := by
  have he : (whole A).card = reads A := card_biUnion (by simpa using hd)
  exact ⟨he.symm, by rw [he, mul_assoc]⟩

/-- The common screen cancels from the additional staged bytes. -/
theorem extra_bytes (A : Masks g b) (screen : ℕ) :
    screen + 512 * reads A = screen + 512 * (whole A).card +
      512 * (reads A - (whole A).card) := by
  have h := (hbm_chain A).1
  omega

/-- Count ambiguous incidences by pool, then by row. -/
private theorem count_by_pool (A : Masks g b) :
    ∑ p ∈ whole A, multiplicity A p = pairs A := by
  unfold multiplicity pairs
  rw [sum_comm]
  apply sum_congr rfl
  intro t _
  simp_rw [card_eq_sum_ones, sum_filter]
  rw [sum_comm]
  apply sum_congr rfl
  intro j _
  rw [← sum_filter]
  have he : (whole A).filter (· ∈ A t j) = A t j := by
    ext p
    exact mem_filter.trans ⟨And.right, fun h => ⟨tile_sub A t (row_sub A t j h), h⟩⟩
  rw [he]

/-- Replaying precisely the active rows realizes B*ā*I score evaluations. -/
theorem multiplicity_sum (A : Masks g b) {I : ℕ} (hg : 0 < g) (hb : 0 < b) (hI : 0 < I) :
    let B : ℚ := g*b
    let a := (pairs A : ℚ)/(B*I)
    (∑ p ∈ whole A, multiplicity A p) = pairs A ∧ (pairs A : ℚ) = B*a*I := by
  dsimp only
  refine ⟨count_by_pool A, ?_⟩
  have hg' : (g : ℚ) ≠ 0 := by exact_mod_cast hg.ne'
  have hb' : (b : ℚ) ≠ 0 := by exact_mod_cast hb.ne'
  have hI' : (I : ℚ) ≠ 0 := by exact_mod_cast hI.ne'
  field_simp

/-- Sparse simultaneously attains both componentwise lower counts. -/
theorem sparse_pareto (A : Masks g b) :
    (whole A).card ≤ reads A ∧ pairs A ≤ b * reads A := by
  refine ⟨(hbm_chain A).1, ?_⟩
  unfold pairs reads
  rw [mul_sum]
  apply sum_le_sum
  intro t _
  simpa using sum_le_sum (s := univ) (fun j _ => card_le_card (row_sub A t j))

/-- Every schedule evaluating all unresolved pairs must cover both projections. -/
theorem sparse_minimal (A E : Masks g b) (loaded : Finset ℕ)
    (work : ∀ t j, A t j ⊆ E t j) (load : ∀ t j, A t j ⊆ loaded) :
    (whole A).card ≤ loaded.card ∧ pairs A ≤ pairs E := by
  refine ⟨card_le_card ?_, sum_le_sum fun t _ => sum_le_sum fun j _ => card_le_card (work t j)⟩
  intro p hp
  obtain ⟨t, _, ht⟩ := mem_biUnion.mp hp
  obtain ⟨j, _, hj⟩ := mem_biUnion.mp ht
  exact load t j hj

/-- Compare metadata with the saved dense work in the same cost units. -/
theorem metadata_crossover (A : Masks g b) (cost overhead : ℚ) :
    overhead + cost * (pairs A : ℚ) < cost * (b * reads A : ℕ) ↔
      overhead < cost * ((b * reads A : ℕ) - (pairs A : ℚ)) := by
  constructor <;> intro h <;> linarith

/-- For threshold two the low group consists exactly of singletons. -/
theorem multiplicity_partition (A : Masks g b) (τ : ℕ) :
    let H := (whole A).filter fun p => τ ≤ multiplicity A p
    let L := (whole A).filter fun p => multiplicity A p < τ
    Disjoint H L ∧ H ∪ L = whole A ∧
    (∑ p ∈ H, multiplicity A p) + (∑ p ∈ L, multiplicity A p) = pairs A ∧
    (whole A).filter (fun p => multiplicity A p < 2) =
      (whole A).filter (fun p => multiplicity A p = 1) := by
  dsimp only
  have hd : Disjoint ((whole A).filter fun p => τ ≤ multiplicity A p)
      ((whole A).filter fun p => multiplicity A p < τ) :=
    disjoint_left.mpr fun p h k => (mem_filter.mp k).2.not_ge (mem_filter.mp h).2
  have he : ((whole A).filter fun p => τ ≤ multiplicity A p) ∪
      ((whole A).filter fun p => multiplicity A p < τ) = whole A := by
    ext p
    simp only [mem_union, mem_filter]
    grind
  refine ⟨hd, he, ?_, ?_⟩
  · rw [← sum_union hd, he, count_by_pool]
  · ext p
    simp only [mem_filter]
    constructor
    · rintro ⟨hp, hlt⟩
      obtain ⟨t, _, ht⟩ := mem_biUnion.mp hp
      obtain ⟨j, _, hj⟩ := mem_biUnion.mp ht
      have hpos : 0 < ((univ : Finset (Fin b)).filter fun i => p ∈ A t i).card :=
        card_pos.mpr ⟨j, mem_filter.mpr ⟨mem_univ _, hj⟩⟩
      have hle := single_le_sum (f := fun s => (univ.filter fun i => p ∈ A s i).card)
        (fun _ _ => Nat.zero_le _) (mem_univ t)
      exact ⟨hp, by unfold multiplicity at hlt ⊢; omega⟩
    · rintro ⟨hp, he⟩
      exact ⟨hp, by omega⟩

/-- Finite-incidence constraints on any physically possible pair of fractions. -/
theorem feasible_union (A : Masks g b) (I : ℕ) (bank : (whole A).card ≤ I)
    {B a u : ℚ} (hB : 0 < B) (hI : 0 < (I : ℚ)) (size : B = (g*b : ℕ))
    (ha : (pairs A : ℚ) = B*a*I) (hu : ((whole A).card : ℚ) = u*I) :
    a ≤ u ∧ u ≤ min 1 (B*a) := by
  have per : reads A ≤ g*(whole A).card := by
    simpa [reads] using sum_le_sum (s := univ) fun t _ => card_le_card (tile_sub A t)
  have bound := (sparse_pareto A).2.trans (Nat.mul_le_mul_left b per)
  rw [← mul_assoc, mul_comm b g] at bound
  have upper := (hbm_chain A).1.trans (hbm_chain A).2
  have hb' : (pairs A : ℚ) ≤ (g*b : ℕ)*((whole A).card : ℚ) := by exact_mod_cast bound
  rw [← size, ha, hu, ← mul_assoc] at hb'
  have h₁ : u*I ≤ B*a*I := by rw [← hu, ← ha]; exact_mod_cast upper
  have h₂ : u*I ≤ 1*(I : ℚ) := by rw [← hu, one_mul]; exact_mod_cast bank
  exact ⟨(mul_le_mul_iff_right₀ hB).mp ((mul_le_mul_iff_left₀ hI).mp hb'),
    le_min ((mul_le_mul_iff_left₀ hI).mp h₂) ((mul_le_mul_iff_left₀ hI).mp h₁)⟩

noncomputable section

/-- Four prepared heads, a shared native pooled key, and the positive-part score. -/
def score {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (scale : ℝ) (q : Fin 4 → E) (key : E) :=
  scale * ∑ h, max (inner ℝ (q h) key) 0

/-- Each ReLU is nonexpansive and the shared key bounds all four inner products. -/
theorem score_lipschitz {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {scale : ℝ} (hs : 0 ≤ scale) (q anchor : Fin 4 → E) (key : E) :
    |score scale q key - score scale anchor key| ≤
      scale * (∑ h, ‖q h - anchor h‖) * ‖key‖ := by
  unfold score
  rw [← mul_sub, abs_mul, abs_of_nonneg hs, ← sum_sub_distrib, mul_assoc, sum_mul]
  apply mul_le_mul_of_nonneg_left _ hs
  refine (abs_sum_le_sum_abs ..).trans (sum_le_sum fun h _ => ?_)
  apply (abs_max_sub_max_le_abs ..).trans
  rw [← inner_sub_left]
  exact abs_real_inner_le_norm ..

/-- Rank-count characterization of a K-th largest score, retaining all cutoff ties. -/
def IsKth (bank : Finset ℕ) (k : ℕ) (s : ℕ → ℝ) (v : ℝ) : Prop :=
  k ≤ (bank.filter fun p => v ≤ s p).card ∧ (bank.filter fun p => v < s p).card < k

private theorem kth_upper {bank : Finset ℕ} {k : ℕ} {s f : ℕ → ℝ} {v z d : ℝ}
    (hs : IsKth bank k s v) (hf : IsKth bank k f z) (h : ∀ p ∈ bank, s p ≤ f p + d) :
    v ≤ z + d := by
  by_contra! hn
  have sub : (bank.filter fun p => v ≤ s p) ⊆ bank.filter fun p => z < f p := by
    intro p hp
    obtain ⟨hm, hv⟩ := mem_filter.mp hp
    exact mem_filter.mpr ⟨hm, by linarith [h p hm]⟩
  exact (hs.1.trans (card_le_card sub)).not_gt hf.2

/-- The K-th largest score has sup-norm Lipschitz constant one on a common bank. -/
theorem kth_shift {bank : Finset ℕ} {k : ℕ} {s f : ℕ → ℝ} {v z d : ℝ}
    (hs : IsKth bank k s v) (hf : IsKth bank k f z)
    (h : ∀ p ∈ bank, |s p - f p| ≤ d) : |v-z| ≤ d := by
  apply abs_le.mpr
  have h₁ := kth_upper hs hf (d := d) (fun p hp => by linarith [(abs_le.mp (h p hp)).2])
  have h₂ := kth_upper hf hs (d := d) (fun p hp => by linarith [(abs_le.mp (h p hp)).1])
  constructor <;> linarith

/-- Closed conservative ambiguity test for interval ranking. -/
def boundary (bank : Finset ℕ) (lo hi : ℕ → ℝ) (tLo tHi : ℝ) :=
  bank.filter fun p => tLo ≤ hi p ∧ lo p ≤ tHi

/-- w bounds true-score-to-endpoint distance on the whole row. -/
theorem interval_boundary {bank : Finset ℕ} {k p : ℕ} {s lo hi : ℕ → ℝ} {v l h w : ℝ}
    (hs : IsKth bank k s v) (hl : IsKth bank k lo l) (hh : IsKth bank k hi h)
    (left : ∀ i ∈ bank, |s i - lo i| ≤ w) (right : ∀ i ∈ bank, |s i - hi i| ≤ w)
    (hp : p ∈ boundary bank lo hi l h) : |s p-v| ≤ 2*w := by
  obtain ⟨hm, hlp, hhp⟩ := mem_filter.mp hp
  obtain ⟨h₁, h₂⟩ := abs_le.mp (kth_shift hs hl left)
  obtain ⟨h₃, h₄⟩ := abs_le.mp (kth_shift hs hh right)
  obtain ⟨h₅, h₆⟩ := abs_le.mp (left p hm)
  obtain ⟨h₇, h₈⟩ := abs_le.mp (right p hm)
  exact abs_le.mpr ⟨by linarith, by linarith⟩

/-- Transport all row boundaries to the anchor. The threshold shift is derived from scores. -/
theorem union_band (rows bank : Finset ℕ) (A : ℕ → Finset ℕ) (s : ℕ → ℕ → ℝ)
    (anchor : ℕ → ℝ) (v : ℕ → ℝ) (k : ℕ) {z w d : ℝ} (hz : IsKth bank k anchor z)
    (hv : ∀ r ∈ rows, IsKth bank k (s r) (v r))
    (drift : ∀ r ∈ rows, ∀ p ∈ bank, |s r p-anchor p| ≤ d)
    (amb : ∀ r ∈ rows, ∀ p ∈ A r, p ∈ bank ∧ |s r p-v r| ≤ 2*w) :
    rows.biUnion A ⊆ bank.filter fun p => |anchor p-z| ≤ 2*(w+d) := by
  intro p hp
  obtain ⟨r, hr, hm⟩ := mem_biUnion.mp hp
  obtain ⟨hb, h₁⟩ := amb r hr p hm
  obtain ⟨ha, hc⟩ := abs_le.mp h₁
  obtain ⟨hd, he⟩ := abs_le.mp (drift r hr p hb)
  obtain ⟨hf, hg⟩ := abs_le.mp (kth_shift (hv r hr) hz (drift r hr))
  exact mem_filter.mpr ⟨hb, abs_le.mpr ⟨by linarith, by linarith⟩⟩

/-- A closed-band count uses the strict CDF on the lower edge, even at atoms. -/
theorem cdf_envelope (U bank : Finset ℕ) (s : ℕ → ℝ) (z R : ℝ)
    (h : U ⊆ bank.filter fun p => |s p-z| ≤ R) :
    U.card ≤ (bank.filter fun p => s p ≤ z+R).card - (bank.filter fun p => s p < z-R).card := by
  by_cases hr : 0 ≤ R
  · have sub : (bank.filter fun p => s p < z-R) ⊆ bank.filter fun p => s p ≤ z+R := by
      intro p hp
      obtain ⟨hm, hv⟩ := mem_filter.mp hp
      exact mem_filter.mpr ⟨hm, by linarith⟩
    rw [← card_sdiff_of_subset sub]
    apply card_le_card
    intro p hp
    obtain ⟨hm, hv⟩ := mem_filter.mp (h hp)
    obtain ⟨hl, hu⟩ := abs_le.mp hv
    exact mem_sdiff.mpr ⟨mem_filter.mpr ⟨hm, by linarith⟩, fun hd => by
      linarith [(mem_filter.mp hd).2]⟩
  · have he : U = ∅ := eq_empty_iff_forall_notMem.mpr fun p hp =>
      hr ((abs_nonneg _).trans (mem_filter.mp (h hp)).2)
    simp [he]

/-- A width-two enclosure can put a truly ambiguous loser more than two below the cutoff. -/
theorem halfwidth_obstruction :
    let bank : Finset ℕ := {0, 1}
    let lo := fun p : ℕ => if p = 0 then (1.875 : ℝ) else 0
    let hi := fun p : ℕ => lo p + 2
    let s := fun p : ℕ => if p = 0 then (3.75 : ℝ) else 0.25
    IsKth bank 1 lo 1.875 ∧ IsKth bank 1 hi 3.875 ∧ IsKth bank 1 s 3.75 ∧
      1 ∈ boundary bank lo hi 1.875 3.875 ∧ 2*(1 : ℝ) < |s 1-3.75| := by
  norm_num [IsKth, boundary, filter_insert, filter_singleton]

/-- Squared four-head drift estimate at equal head norms and scale 1/√128. -/
def driftSq (q k c : ℚ) := 16/128 * (2*(1-c)) * q^2 * k^2

/-- Exact equal-norm drift identity and squared comparisons at the three reported medians. -/
theorem drift_calibration {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (x y : E) {c : ℝ} (hn : ‖y‖ = ‖x‖) (hc : inner ℝ x y = c * ‖x‖^2) :
    ‖x-y‖^2 = 2*(1-c)*‖x‖^2 ∧
    27.46^2 < driftSq 11.09898 10.91821 0.79456 ∧ driftSq 11.09898 10.91821 0.79456 < 27.47^2 ∧
    30.91^2 < driftSq 11.254698 11.398773 0.76775 ∧ driftSq 11.254698 11.398773 0.76775 < 30.92^2 ∧
    28.95^2 < driftSq 11.24591 11.155491 0.78692 ∧ driftSq 11.24591 11.155491 0.78692 < 28.96^2 := by
  constructor
  · rw [norm_sub_sq_real, hn, hc]
    ring
  · norm_num [driftSq]

end

/-- Union probability under the homogeneous, per-ID independent-row model. -/
def iidUnion (a : ℚ) (n : ℕ) := 1-(1-a)^n

/-- A marginal reduction strictly helps, with a union contraction factor at most κ. -/
theorem tightening_law {a κ : ℚ} (ha : 0 < a) (hu : a ≤ 1) (hk : 1 < κ) {n : ℕ}
    (hn : 0 < n) : iidUnion (a/κ) n < iidUnion a n ∧ iidUnion a n ≤ κ*iidUnion (a/κ) n ∧
      (1-iidUnion (a/κ) n)/(1-iidUnion a n) = ((1-a/κ)/(1-a))^n := by
  have hk' : 0 < κ := by linarith
  have hlt : a/κ < a := (div_lt_iff₀ hk').mpr (by nlinarith)
  have hm : 1-a < 1-a/κ := by linarith
  constructor
  · unfold iidUnion
    linarith [pow_lt_pow_left₀ hm (sub_nonneg.mpr hu) hn.ne']
  constructor
  · have he (x : ℚ) : iidUnion x n = x * ∑ i ∈ range n, (1-x)^i := by
      unfold iidUnion
      linarith [geom_sum_mul (1-x) n]
    rw [he, he, ← mul_assoc, mul_div_cancel₀ _ hk'.ne']
    exact mul_le_mul_of_nonneg_left
      (sum_le_sum fun i _ => pow_le_pow_left₀ (sub_nonneg.mpr hu) hm.le i) ha.le
  · simp [iidUnion, div_pow]

/-- A bound on each joint miss probability gives an additive error on the tightening gain. -/
theorem dependent_gain {a κ uOld uNew eOld eNew : ℚ} (n : ℕ)
    (old : |(1-uOld)-(1-a)^n| ≤ eOld) (new : |(1-uNew)-(1-a/κ)^n| ≤ eNew) :
    |(uOld-uNew)-(iidUnion a n-iidUnion (a/κ) n)| ≤ eOld+eNew := by
  unfold iidUnion
  obtain ⟨ho, hp⟩ := abs_le.mp old
  obtain ⟨hl, hh⟩ := abs_le.mp new
  exact abs_le.mpr ⟨by linarith, by linarith⟩

/-- Integer parts in basis points, in refinement-width order 4, 8, 16, 32. -/
def basisPoints (a : ℚ) := [4,8,16,32].map fun n =>
  (⌊10000*iidUnion a n⌋, ⌊10000*iidUnion (a/2) n⌋)

/-- Each entry certifies a half-open rational interval of width 1/10000. -/
theorem calibrated_unions :
    basisPoints 0.0796 = [(2823,1499),(4849,2774),(7347,4778),(9296,7273)] ∧
    basisPoints 0.1328 = [(4344,2402),(6801,4228),(8976,6669),(9895,8890)] ∧
    basisPoints 0.1311 = [(4299,2375),(6750,4186),(8944,6620),(9888,8857)] := by
  norm_num [basisPoints, List.map, iidUnion]

/-- With aligned screen records the two separate resource-win regions actually coincide. -/
theorem resource_gates {a u : ℚ} (h : a ≤ u) :
    (136/512+u < 1 ∧ 1/4+u < 1 ↔ u < 47/64 ∧ u < 3/4) ∧
    (136/512+u < 1 ∧ 1/4+a < 1 ↔ u < 47/64 ∧ a < 3/4) ∧
    ((u < 47/64 ∧ u < 3/4) ↔ (u < 47/64 ∧ a < 3/4)) := by
  constructor
  · constructor <;> rintro ⟨h₁, h₂⟩ <;> constructor <;> linarith
  constructor
  · constructor <;> rintro ⟨h₁, h₂⟩ <;> constructor <;> linarith
  · constructor <;> rintro ⟨h₁, h₂⟩ <;> exact ⟨h₁, by linarith⟩

/-- Time in units of the native score pass's memory time. ρ is its compute/memory time ratio. -/
def staged (ρ x y O : ℚ) := max (136/512) (ρ/4) + max x (ρ*y) + O

/-- Remaining normalized latency budget for the refinement pass after screening and overhead `O`. -/
def budget (ρ O : ℚ) := max 1 ρ - max (136/512) (ρ/4) - O

/-- For dense sub-tiles use x = summed local union sizes / I and y = x/g. -/
theorem staged_map {ρ : ℚ} (hρ : 0 < ρ) (x y O : ℚ) :
    staged ρ x y O < max 1 ρ ↔ x < budget ρ O ∧ y < budget ρ O / ρ := by
  unfold staged budget
  rw [lt_div_iff₀ hρ, mul_comm y ρ, ← max_lt_iff]
  constructor <;> intro <;> linarith

/-- Native per-pool work is 32,768 FLOPs and 512 B at 32 rows. -/
def ridge (bw rate : ℚ) := 64*bw/(1000*rate)

/-- Exact zero-overhead read and compute ceilings for the three device models. -/
theorem hardware_budgets :
    let limits := fun ρ => (budget ρ 0, budget ρ 0 / ρ)
    limits (ridge 876.8 11.76) = (4384/1225, 3/4) ∧
    limits (ridge 960 61.4) = (72209/98240, 72209/98304) ∧
    limits (ridge 873.8 37.3) = (52428/46625, 3/4) := by
  norm_num [budget, ridge]

/-- XTX reaches the aligned HBM floor in both sparse stages. Its dense refine pays the ALU ridge. -/
theorem xtx_separation :
    let ρ := ridge 960 61.4
    0.45 < ρ*0.45 ∧ staged ρ 0.45 0.12 0 = 229/320 ∧
    staged ρ 0.45 0.45 0 = 351659/491200 ∧ (229/320 : ℚ) < 351659/491200 := by
  norm_num [ridge, staged]

/-- At the same point MI50 sparse is still compute-limited, and 3090 switches ridge at refine. -/
theorem other_ridges :
    let m := ridge 876.8 11.76
    let n := ridge 873.8 37.3
    0.45 < m*0.12 ∧ staged m 0.45 0.12 0 = 162208/91875 ∧ staged m 0.45 0.45 0 = 8768/2625 ∧
    n*0.12 < 0.45 ∧ 0.45 < n*0.45 ∧ staged n 0.45 0.12 0 = 153829/186500 ∧
    staged n 0.45 0.45 0 = 244664/233125 := by
  norm_num [ridge, staged]

/-- Permuting the same 32 row masks preserves (u,a) and can double the b=2 load count. -/
theorem layout_witness :
    let clustered : Masks 16 2 := fun t _ => {t.val % 2}
    let interleaved : Masks 16 2 := fun _ j => {j.val}
    whole clustered = whole interleaved ∧ pairs clustered = 32 ∧ pairs interleaved = 32 ∧
      reads clustered = 16 ∧ reads interleaved = 32 := by
  decide

/-- If all rows need the same IDs, sparse ties dense work at every width. -/
theorem identical_work (g b : ℕ) [NeZero g] [NeZero b] (S : Finset ℕ) :
    let A : Masks g b := fun _ _ => S
    whole A = S ∧ reads A = g*S.card ∧ pairs A = b*reads A := by
  have constUnion (n : ℕ) [NeZero n] : (univ : Finset (Fin n)).biUnion (fun _ => S) = S := by
    ext p
    simp
  have ht : tile (fun (_ : Fin g) (_ : Fin b) => S) = fun _ => S := funext fun _ => constUnion b
  simp [whole, reads, pairs, ht, constUnion, mul_left_comm]

end MLResearch.QFNCrossRowAmbiguityAndSubTileSchedule
