/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import Mathlib.Data.Finset.Card
import Mathlib.Data.Rat.Defs
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic

/-!
# Tile packing and verified progress

Rows include the shared condition. A stage charges its own execution extent,
which can differ from the live row count used to choose a capture bucket.
All prices are exact rationals. Hardware comparisons use the price sources
and the fair binary continuation model in `qfn_mtp_tree_experiments.py`.
-/

namespace MLResearch.MTPTileAndThroughput

/-- Number of width-`r` panel visits charged for `m` rows. -/
def passes (m r : ℕ) : ℕ := (m + r - 1) / r

/-- Unoccupied slots in the final tile for a budget of `b` additional rows. -/
def slack (b r : ℕ) : ℕ := r * passes (b + 1) r - (b + 1)

/-- At most `t` visits suffice exactly when their total capacity covers the rows. -/
theorem passes_le_iff (m r t : ℕ) (hr : 0 < r) : passes m r ≤ t ↔ m ≤ t * r := by
  unfold passes
  rw [← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul hr, Nat.succ_mul]
  omega

/-- An empty population needs zero visits at every positive tile width. -/
theorem passes_zero (r : ℕ) (hr : 0 < r) : passes 0 r = 0 :=
  Nat.eq_zero_of_le_zero ((passes_le_iff 0 r 0 hr).2 (by simp))

/-- Increasing the population at fixed width cannot reduce its visit count. -/
theorem passes_mono (r : ℕ) (hr : 0 < r) : Monotone (fun m => passes m r) := by
  intro m n h
  exact (passes_le_iff _ _ _ hr).2 (h.trans ((passes_le_iff _ _ _ hr).1 le_rfl))

/-- For a nonempty population the last visit is needed and covers the last row. -/
theorem passes_spec (m r : ℕ) (hm : 0 < m) (hr : 0 < r) :
    (passes m r - 1) * r < m ∧ m ≤ passes m r * r := by
  have hcap := (passes_le_iff m r (passes m r) hr).1 le_rfl
  have hp : passes m r ≠ 0 := by
    intro hz
    simp [hz] at hcap
    omega
  refine ⟨lt_of_not_ge (fun h => ?_), hcap⟩
  have hle := (passes_le_iff _ _ _ hr).2 h
  omega

/-- The residual capacity is strictly less than one tile. -/
theorem slack_lt_width (b r : ℕ) (hr : 0 < r) : slack b r < r := by
  obtain ⟨hl, hu⟩ := passes_spec (b + 1) r (by omega) hr
  rw [Nat.sub_mul, one_mul] at hl
  unfold slack
  rw [Nat.mul_comm]
  omega

/-- An extension keeps the visit count precisely when it fits the residual capacity. -/
theorem passes_same_iff_add_le_slack (b r j : ℕ) (hr : 0 < r) :
    passes (b + 1 + j) r = passes (b + 1) r ↔ j ≤ slack b r := by
  have hm : passes (b + 1) r ≤ passes (b + 1 + j) r :=
    passes_mono r hr (Nat.le_add_right (b + 1) j)
  rw [le_antisymm_iff, passes_le_iff _ _ _ hr]
  have hcap := (passes_spec (b + 1) r (by omega) hr).2
  unfold slack
  rw [Nat.mul_comm r (passes (b + 1) r)]
  omega

/-- The first row past the current slack opens exactly one further visit. -/
theorem passes_succ_at_boundary (b r : ℕ) (hr : 0 < r) :
    passes (b + 1 + slack b r + 1) r = passes (b + 1) r + 1 := by
  have hu := (passes_spec (b + 1) r (by omega) hr).2
  have hb : b + 1 + slack b r = passes (b + 1) r * r := by
    unfold slack
    rw [Nat.mul_comm]
    omega
  rw [hb]
  apply le_antisymm
  · rw [passes_le_iff _ _ _ hr, Nat.succ_mul]
    omega
  · have h := (passes_le_iff (passes (b + 1) r * r + 1) r (passes (b + 1) r) hr).not
    omega

/-- Smallest fitting physical capture width on the supported live range from 2 through 16. -/
def bucket16 (m : ℕ) : ℕ := if m ≤ 2 then 2 else if m ≤ 4 then 4 else if m ≤ 8 then 8 else 16

/-- The bounded graph inventory. -/
def captureWidths : Finset ℕ := {2, 4, 8, 16}

/-- Every selected bucket is present in the graph inventory. -/
theorem bucket16_mem (m : ℕ) : bucket16 m ∈ captureWidths := by
  unfold bucket16
  split_ifs <;> decide

/-- A supported live extent fits in its selected bucket. -/
theorem bucket16_covers (m : ℕ) (hm : m ≤ 16) : m ≤ bucket16 m := by
  unfold bucket16
  split_ifs <;> omega

/-- Every fitting inventory member is at least as wide as the selected bucket. -/
theorem bucket16_minimal (m w : ℕ) (hw : w ∈ captureWidths) (hfit : m ≤ w) :
    bucket16 m ≤ w := by
  simp only [captureWidths, Finset.mem_insert, Finset.mem_singleton] at hw
  unfold bucket16
  split_ifs <;> omega

/-- Enlarging the live extent within the capture range weakly enlarges the physical bucket. -/
theorem bucket16_mono {m n : ℕ} (hmn : m ≤ n) (hn : n ≤ 16) : bucket16 m ≤ bucket16 n :=
  bucket16_minimal _ _ (bucket16_mem n) (hmn.trans (bucket16_covers _ hn))

/-- Inside the supported range, bucket stability is equivalent to fitting its unused slots. -/
theorem bucket16_same_iff {m j : ℕ} (hbound : m + j ≤ 16) :
    bucket16 (m + j) = bucket16 m ↔ j ≤ bucket16 m - m := by
  have hm := bucket16_covers m (by omega)
  have hj := bucket16_covers (m + j) hbound
  constructor
  · intro h
    omega
  · intro h
    exact le_antisymm (bucket16_minimal _ _ (bucket16_mem m) (by omega))
      (bucket16_mono (by omega) hbound)

/-- Geometry of one unchanged stage, including its charged extent before the extension. -/
structure Stage where
  /-- Rows charged to this stage, including the condition. -/
  chargedRows : ℕ
  /-- Physical reuse width of this stage. -/
  width : ℕ
  /-- The stage includes a condition row. -/
  rows_pos : 0 < chargedRows
  /-- A visit can serve at least one row. -/
  width_pos : 0 < width

/-- Capacity after clipping an initial limit by the residual slots of every stage. -/
def stageCapacity (limit : ℕ) (stages : List Stage) : ℕ :=
  stages.foldr (fun s cap => min (slack (s.chargedRows - 1) s.width) cap) limit

/-- Largest live extension preserving all fixed stage counts and the physical capture bucket. -/
def stableCapacity (m : ℕ) (stages : List Stage) : ℕ :=
  stageCapacity (min (16 - m) (bucket16 m - m)) stages

private theorem le_stageCapacity_iff (j limit : ℕ) (stages : List Stage) :
    j ≤ stageCapacity limit stages ↔ j ≤ limit ∧
      ∀ s ∈ stages, passes (s.chargedRows + j) s.width = passes s.chargedRows s.width := by
  induction stages with
  | nil => simp [stageCapacity]
  | cons s ss ih =>
    have hs := passes_same_iff_add_le_slack (s.chargedRows - 1) s.width j s.width_pos
    rw [Nat.sub_add_cancel s.rows_pos] at hs
    change j ≤ min _ (stageCapacity limit ss) ↔ _
    rw [le_min_iff, ← hs, ih]
    simp only [List.forall_mem_cons]
    tauto

/-- Characterize every simultaneous extension, including the maximum itself. -/
theorem stableCapacity_spec (m j : ℕ) (hm : m ≤ 16) (stages : List Stage) :
    j ≤ stableCapacity m stages ↔
      m + j ≤ 16 ∧ bucket16 (m + j) = bucket16 m ∧
        ∀ s ∈ stages, passes (s.chargedRows + j) s.width = passes s.chargedRows s.width := by
  rw [stableCapacity, le_stageCapacity_iff, le_min_iff]
  constructor
  · rintro ⟨⟨hj, hc⟩, hs⟩
    have hb : m + j ≤ 16 := by omega
    exact ⟨hb, (bucket16_same_iff hb).2 hc, hs⟩
  · rintro ⟨hb, hc, hs⟩
    exact ⟨⟨by omega, (bucket16_same_iff hb).1 hc⟩, hs⟩

/-- Six live rows have two graph slots and respectively zero, two and two stage slots. -/
theorem six_row_slacks :
    bucket16 6 - 6 = 2 ∧ slack 5 2 = 0 ∧ slack 5 4 = 2 ∧ slack 5 8 = 2 := by decide

/-- At six live rows the width-four and width-eight stages can grow together by two.
Including the width-two stage exhausts the simultaneous capacity. -/
theorem six_row_stableCapacity :
    stableCapacity 6 [⟨6, 4, by decide, by decide⟩, ⟨6, 8, by decide, by decide⟩] = 2 ∧
      stableCapacity 6 [⟨6, 2, by decide, by decide⟩, ⟨6, 4, by decide, by decide⟩,
        ⟨6, 8, by decide, by decide⟩] = 0 := by decide

/-- Nine rows have seven graph slots, but a width-four stage limits the extension to three. -/
theorem nine_row_slacks :
    bucket16 9 - 9 = 7 ∧ slack 8 4 = 3 ∧
      stableCapacity 9 [⟨9, 4, by decide, by decide⟩] = 3 := by decide


/-- A strict throughput improvement is equivalent to the marginal cross-product test. -/
theorem strict_rate_step (R t g h : ℚ) (ht : 0 < t) (hth : 0 < t + h) :
    R / t < (R + g) / (t + h) ↔ R * h < g * t := by
  rw [div_lt_div_iff₀ ht hth]
  constructor <;> intro hi <;> linarith

/-- The weak cross-product test also allows a throughput tie. -/
theorem weak_rate_step (R t g h : ℚ) (ht : 0 < t) (hth : 0 < t + h) :
    R / t ≤ (R + g) / (t + h) ↔ R * h ≤ g * t := by
  rw [div_le_div_iff₀ ht hth]
  constructor <;> intro hi <;> linarith

/-- Equal marginal cross-products give exactly the rate ties. -/
theorem tie_rate_step (R t g h : ℚ) (ht : 0 < t) (hth : 0 < t + h) :
    R / t = (R + g) / (t + h) ↔ R * h = g * t := by
  rw [div_eq_div_iff ht.ne' hth.ne']
  constructor <;> intro hi <;> linarith

/-- Inside an existing tile only the incremental row price is charged. -/
theorem within_tile_rate (R t g a : ℚ) (ht : 0 < t) (ha : 0 < t + a) :
    R / t < (R + g) / (t + a) ↔ R * a < g * t :=
  strict_rate_step _ _ _ _ ht ha

/-- Crossing a tile boundary charges the incremental row price and one panel visit. -/
theorem boundary_rate (R t g a w : ℚ) (ht : 0 < t) (haw : 0 < t + (a + w)) :
    R / t < (R + g) / (t + (a + w)) ↔ R * (a + w) < g * t :=
  strict_rate_step _ _ _ _ ht haw

/-- On a flat price interval, all prefixes of nonnegative gains are dominated by its end. -/
theorem flat_plateau_end (R : ℚ) (g price : ℕ → ℚ) {j n : ℕ} (hj : j ≤ n)
    (hg : ∀ i < n, 0 ≤ g i) (hp : price j = price n) (ht : 0 < price n) :
    (R + ∑ i ∈ Finset.range j, g i) / price j ≤
      (R + ∑ i ∈ Finset.range n, g i) / price n := by
  rw [hp]
  apply div_le_div_of_nonneg_right _ ht.le
  exact add_le_add_right (Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono hj)
    (fun i hi _ => hg i (Finset.mem_range.mp hi))) R

/-- On a flat price interval any positive total gain gives a strict improvement. -/
theorem flat_plateau_strict (R t gain : ℚ) (ht : 0 < t) (hg : 0 < gain) :
    R / t < (R + gain) / t :=
  (div_lt_div_iff_of_pos_right ht).2 (by linarith)

/-- After a failed first step, no prefix of nonincreasing gains recovers the initial rate
when each row costs the same positive amount. -/
theorem affine_no_recovery (R t a : ℚ) (g : ℕ → ℚ) (j : ℕ) (ht : 0 < t) (ha : 0 < a)
    (hg : Antitone g) (hfail : (R + g 0) / (t + a) ≤ R / t) :
    (R + ∑ i ∈ Finset.range j, g i) / (t + j * a) ≤ R / t := by
  have hfirst : g 0 * t ≤ R * a := by
    simpa only [not_lt] using
      (strict_rate_step R t (g 0) a ht (by positivity)).not.mp (not_lt.mpr hfail)
  have hb : ∑ i ∈ Finset.range j, g i ≤ (j : ℚ) * g 0 := by
    simpa using Finset.sum_le_sum (s := Finset.range j) (fun i _ => hg (Nat.zero_le i))
  have h₁ := mul_le_mul_of_nonneg_right hb ht.le
  have h₂ := mul_le_mul_of_nonneg_left hfirst (Nat.cast_nonneg (α := ℚ) j)
  rw [div_le_div_iff₀ (by positivity) ht]
  linarith

/-- Compare a whole bundle at the next price directly to the incumbent. -/
theorem next_plateau_wins_iff (R t h : ℚ) (g : ℕ → ℚ) (n : ℕ)
    (ht : 0 < t) (hth : 0 < t + h) :
    R / t < (R + ∑ i ∈ Finset.range n, g i) / (t + h) ↔
      R * h < (∑ i ∈ Finset.range n, g i) * t :=
  strict_rate_step _ _ _ _ ht hth

/-- At a common next-plateau price, some prefix wins exactly when the end passes the test. -/
theorem flat_lookahead_iff (R t h : ℚ) (g : ℕ → ℚ) (n : ℕ) (hn : 0 < n)
    (ht : 0 < t) (hth : 0 < t + h) (hg : ∀ i < n, 0 ≤ g i) :
    (∃ j, 0 < j ∧ j ≤ n ∧ R / t < (R + ∑ i ∈ Finset.range j, g i) / (t + h)) ↔
      R * h < (∑ i ∈ Finset.range n, g i) * t := by
  rw [← next_plateau_wins_iff _ _ _ _ _ ht hth]
  constructor
  · rintro ⟨j, _, hj, hwin⟩
    exact hwin.trans_le (flat_plateau_end R g (fun _ => t + h) hj hg rfl hth)
  · exact fun hwin => ⟨n, hn, le_rfl, hwin⟩

/-- With one price step of two and four successive gains of one eighth, a single row loses
while the four-row bundle wins. -/
theorem four_row_lookahead :
    ((2 + 1 / 8) / (10 + 2) : ℚ) < 2 / 10 ∧
      (2 / 10 : ℚ) < (2 + ∑ _i ∈ Finset.range 4, (1 / 8 : ℚ)) / (10 + 2) := by
  norm_num

/-! ## Routed expert populations -/

section Routes

variable {α : Type*} [DecidableEq α]

/-- Distinct experts used by at least one row. -/
def seen : List (Finset α) → Finset α
  | [] => ∅
  | row :: rows => row ∪ seen rows

/-- Number of rows selecting expert `e`. -/
def hits (rows : List (Finset α)) (e : α) : ℕ :=
  rows.countP (fun row => e ∈ row)

/-- Sum of overlaps with earlier rows, starting from an already active set. -/
def overlap (active : Finset α) : List (Finset α) → ℕ
  | [] => 0
  | row :: rows => (active ∩ row).card + overlap (active ∪ row) rows

private theorem overlap_from (rows : List (Finset α)) (k : ℕ)
    (hk : ∀ row ∈ rows, row.card = k) (active : Finset α) :
    (active ∪ seen rows).card + overlap active rows = active.card + rows.length * k := by
  induction rows generalizing active with
  | nil => simp [seen, overlap]
  | cons row rows ih =>
    have hrow := hk row List.mem_cons_self
    have htail := ih (fun s hs => hk s (List.mem_cons_of_mem _ hs)) (active ∪ row)
    have hcard := Finset.card_union_add_card_inter active row
    simp only [seen, overlap, ← Finset.union_assoc, List.length_cons, Nat.succ_mul]
    omega

/-- Distinct experts and earlier-row overlaps partition all row/expert incidences. -/
theorem seen_add_overlap (rows : List (Finset α)) (k : ℕ) (hk : ∀ row ∈ rows, row.card = k) :
    (seen rows).card + overlap ∅ rows = rows.length * k := by
  simpa using overlap_from rows k hk ∅

private theorem hits_cons (row : Finset α) (rows : List (Finset α)) (e : α) :
    hits (row :: rows) e = hits rows e + if e ∈ row then 1 else 0 := by
  simp only [hits, List.countP_cons, decide_eq_true_eq]

/-- The route union is the support of the expert hit counts. -/
theorem mem_seen_iff (rows : List (Finset α)) (e : α) : e ∈ seen rows ↔ 0 < hits rows e := by
  induction rows with
  | nil => simp [seen, hits]
  | cons row rows ih =>
    rw [seen, Finset.mem_union, ih, hits_cons]
    by_cases he : e ∈ row <;> simp [he]

/-- Counting incidences by expert gives the same total as counting by row. -/
theorem sum_hits [Fintype α] (rows : List (Finset α)) (k : ℕ) (hk : ∀ row ∈ rows, row.card = k) :
    ∑ e, hits rows e = rows.length * k := by
  induction rows with
  | nil => simp [hits]
  | cons row rows ih =>
    have htail := ih (fun s hs => hk s (List.mem_cons_of_mem _ hs))
    simp only [hits_cons, Finset.sum_add_distrib, Finset.sum_boole, Finset.filter_mem_eq_inter,
      Finset.univ_inter, Nat.cast_id, List.length_cons, Nat.succ_mul]
    rw [htail, hk row List.mem_cons_self]

/-- Removing one first hit per active expert leaves precisely the repeated selections. -/
theorem sum_repeated_hits [Fintype α] (rows : List (Finset α)) (k : ℕ)
    (hk : ∀ row ∈ rows, row.card = k) :
    ∑ e : α with 0 < hits rows e, (hits rows e - 1) = rows.length * k - (seen rows).card := by
  have hsupport : Finset.univ.filter (fun e => 0 < hits rows e) = seen rows := by
    ext e
    simp [mem_seen_iff]
  rw [hsupport]
  have htotal : ∑ e ∈ seen rows, hits rows e = rows.length * k := by
    rw [← sum_hits rows k hk]
    apply Finset.sum_subset (Finset.subset_univ _)
    intro e _ he
    exact Nat.eq_zero_of_not_pos (fun hp => he ((mem_seen_iff rows e).2 hp))
  have hsplit : ∑ e ∈ seen rows, (hits rows e - 1 + 1) = ∑ e ∈ seen rows, hits rows e :=
    Finset.sum_congr rfl (fun e he => Nat.sub_add_cancel ((mem_seen_iff rows e).1 he))
  rw [Finset.sum_add_distrib, htotal] at hsplit
  simpa using Nat.eq_sub_of_add_eq (by simpa using hsplit :
    (∑ e ∈ seen rows, (hits rows e - 1)) + (seen rows).card = rows.length * k)

/-- The three incidence identities for QFN's ten distinct routes among 512 experts. -/
theorem ten_of_512 (rows : List (Finset (Fin 512))) (hk : ∀ row ∈ rows, row.card = 10) :
    (seen rows).card + overlap ∅ rows = rows.length * 10 ∧
      (∑ e, hits rows e) = rows.length * 10 ∧
      (∑ e : Fin 512 with 0 < hits rows e, (hits rows e - 1)) =
        rows.length * 10 - (seen rows).card :=
  ⟨seen_add_overlap rows 10 hk, sum_hits rows 10 hk, sum_repeated_hits rows 10 hk⟩

end Routes

/-! ## Packed tile schedules -/

/-- Number of full tiles, plus a tail visit exactly when the remainder is positive. -/
theorem passes_eq_full_add_tail (n r : ℕ) (hr : 0 < r) :
    passes n r = n / r + if n % r = 0 then 0 else 1 := by
  have hdiv := Nat.div_add_mod' n r
  have hmod := Nat.mod_lt n hr
  have hcap := (passes_le_iff n r (passes n r) hr).1 le_rfl
  have hlo : n / r ≤ passes n r := Nat.div_le_of_le_mul (by simpa [Nat.mul_comm] using hcap)
  have hhi : passes n r ≤ n / r + 1 :=
    (passes_le_iff _ _ _ hr).2 (by rw [Nat.succ_mul]; omega)
  by_cases hz : n % r = 0
  · have h := (passes_le_iff n r (n / r) hr).2 (by omega)
    simp [hz, le_antisymm h hlo]
  · have h := (passes_le_iff n r (n / r) hr).not.mpr (by omega)
    simp only [hz, ↓reduceIte]
    omega

/-- One more hit buys a visit exactly at a multiple of the width, including zero. -/
theorem panel_increment (n r : ℕ) (hr : 0 < r) :
    passes (n + 1) r = passes n r + if n % r = 0 then 1 else 0 := by
  have hs : passes (n + 1) r = n / r + 1 := by
    unfold passes
    rw [show n + 1 + r - 1 = n + r by omega, Nat.add_div_right n hr]
  rw [hs, passes_eq_full_add_tail n r hr]
  split_ifs <;> omega

/-- The difference of consecutive visit counts is one iff the old hit count is divisible by
the width. -/
theorem panel_increment_iff (n r : ℕ) (hr : 0 < r) :
    passes (n + 1) r - passes n r = 1 ↔ n % r = 0 := by
  rw [panel_increment n r hr]
  split_ifs <;> simp_all

/-- Each visit is nonempty, fits the hardware width, and together the visits serve all hits. -/
def AdmissibleTiles (n r : ℕ) (tiles : List ℕ) : Prop :=
  tiles.sum = n ∧ ∀ x ∈ tiles, 0 < x ∧ x ≤ r

/-- No admissible schedule for one expert uses fewer visits than the ceiling count. -/
theorem passes_le_schedule {n r : ℕ} {tiles : List ℕ} (hr : 0 < r)
    (hs : AdmissibleTiles n r tiles) : passes n r ≤ tiles.length := by
  apply (passes_le_iff _ _ _ hr).2
  rw [← hs.1]
  exact List.sum_le_length_nsmul tiles r fun x hx => (hs.2 x hx).2

/-- Pack all full tiles first, followed by the nonempty tail if present. -/
def packedTiles (n r : ℕ) : List ℕ :=
  List.replicate (n / r) r ++ if n % r = 0 then [] else [n % r]

/-- Full tiles and the optional tail attain the ceiling count while serving every hit. -/
theorem packedTiles_spec (n r : ℕ) (hr : 0 < r) :
    AdmissibleTiles n r (packedTiles n r) ∧ (packedTiles n r).length = passes n r := by
  have hdiv := Nat.div_add_mod' n r
  have hmod := Nat.mod_lt n hr
  rw [passes_eq_full_add_tail n r hr]
  by_cases hz : n % r = 0
  · simp [packedTiles, hz, AdmissibleTiles] at hdiv ⊢
    refine ⟨hdiv, ?_⟩
    rintro x _ _ rfl
    exact ⟨hr, le_rfl⟩
  · simp [packedTiles, hz, AdmissibleTiles, hdiv]
    rintro x (⟨_, rfl⟩ | rfl)
    · exact ⟨hr, le_rfl⟩
    · exact ⟨Nat.pos_of_ne_zero hz, hmod.le⟩

section PanelWork

variable {α : Type*} [DecidableEq α] [Fintype α]

/-- Weighted logical panel volume, in bytes, for expert-specific widths and footprints. -/
def panelWork (rows : List (Finset α)) (r W : α → ℕ) : ℕ :=
  ∑ e, passes (hits rows e) (r e) * W e

/-- Every admissible family of schedules incurs at least the packed panel volume. -/
theorem panelWork_le_schedule (rows : List (Finset α)) (r W : α → ℕ) (tiles : α → List ℕ)
    (hr : ∀ e, 0 < r e) (hs : ∀ e, AdmissibleTiles (hits rows e) (r e) (tiles e)) :
    panelWork rows r W ≤ ∑ e, (tiles e).length * W e :=
  Finset.sum_le_sum fun e _ => Nat.mul_le_mul_right _ (passes_le_schedule (hr e) (hs e))

/-- Packing independently by expert attains the minimum weighted panel volume. -/
theorem panelWork_attained (rows : List (Finset α)) (r W : α → ℕ) (hr : ∀ e, 0 < r e) :
    ∃ tiles : α → List ℕ, (∀ e, AdmissibleTiles (hits rows e) (r e) (tiles e)) ∧
      (∑ e, (tiles e).length * W e) = panelWork rows r W := by
  refine ⟨fun e => packedTiles (hits rows e) (r e), fun e => (packedTiles_spec _ _ (hr e)).1, ?_⟩
  exact Finset.sum_congr rfl fun e _ => congrArg (· * W e) (packedTiles_spec _ _ (hr e)).2

/-- An appended row buys precisely the panels of its selected experts whose old tiles are full. -/
theorem panelWork_append (rows : List (Finset α)) (row : Finset α) (r W : α → ℕ)
    (hr : ∀ e, 0 < r e) :
    panelWork (rows ++ [row]) r W = panelWork rows r W +
      ∑ e ∈ row with hits rows e % r e = 0, W e := by
  unfold panelWork
  rw [Finset.sum_filter, ← Finset.sum_ite_mem_eq row, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro e _
  by_cases he : e ∈ row
  · have happ : hits (rows ++ [row]) e = hits rows e + 1 := by simp [hits, he]
    rw [happ, panel_increment _ _ (hr e), Nat.add_mul]
    simp only [he, ↓reduceIte]
    split_ifs <;> simp
  · have happ : hits (rows ++ [row]) e = hits rows e := by simp [hits, he]
    simp [happ, he]

end PanelWork

/-- The cheaper of two positive-price siblings with identical positive reward has higher rate. -/
theorem same_reward_sibling_dominance (reward cheap costly : ℚ) (hR : 0 < reward)
    (ht : 0 < cheap) (hc : cheap < costly) : reward / costly < reward / cheap := by
  rw [div_lt_div_iff₀ (ht.trans hc) ht]
  exact mul_lt_mul_of_pos_left hc hR

/-- Under the stated additive new-expert price law, only newly activated experts incur that charge. -/
theorem moe_step_iff (R t g fixed c newTime : ℚ) (deltaU : ℕ)
    (hprice : newTime = t + (fixed + c * deltaU)) (ht : 0 < t) (hn : 0 < newTime) :
    R / t < (R + g) / newTime ↔ R * (fixed + c * deltaU) < g * t := by
  subst newTime
  exact strict_rate_step _ _ _ _ ht hn

/-! ## Fair binary rewards and hardware prices -/

/-- Expected eligible rows of a fair binary chain with `b` speculative nodes. -/
def fairChainReward (b : ℕ) : ℚ := 2 - (1 / 2 : ℚ) ^ b

/-- Fair binary reward from filling the first four levels in order, including the condition.
These levels cover every budget in the hardware tables. -/
def fairTreeReward (b : ℕ) : ℚ :=
  1 + (min b 2 : ℕ) / (2 : ℚ) + (min (b - 2) 4 : ℕ) / (4 : ℚ) +
    (min (b - 6) 8 : ℕ) / (8 : ℚ) + (min (b - 14) 16 : ℕ) / (16 : ℚ)

/-- MI50 TP4 greedy TRAIN prices in microseconds, indexed by budget minus one. -/
def mi50Greedy (i : Fin 15) : ℕ :=
  #[33853, 38657, 44485, 50678, 54652, 59379, 64089, 72849, 76018, 81652,
    85536, 90843, 95966, 101074, 104359][i.val]'i.isLt

/-- MI50 TP4 stochastic TRAIN prices in microseconds, indexed by budget minus one. -/
def mi50Stochastic (i : Fin 15) : ℕ :=
  #[34022, 38758, 44734, 50902, 54971, 59622, 64427, 73224, 76427, 82064,
    86158, 91538, 96474, 101630, 104715][i.val]'i.isLt

/-- Expected eligible rows per microsecond at the profile's price for the given budget. -/
def mi50Rate (price : Fin 15 → ℕ) (reward : ℕ → ℚ) (i : Fin 15) : ℚ :=
  reward (i.val + 1) / price i

/-- At the recorded greedy prices, budget two strictly beats every other budget for both shapes. -/
theorem mi50Greedy_optimal (i : Fin 15) : i ≠ 1 →
    mi50Rate mi50Greedy fairTreeReward i < mi50Rate mi50Greedy fairTreeReward 1 ∧
    mi50Rate mi50Greedy fairChainReward i < mi50Rate mi50Greedy fairChainReward 1 := by
  fin_cases i <;> norm_num [mi50Rate, mi50Greedy, fairTreeReward, fairChainReward, Nat.min_def]

/-- At the recorded stochastic prices, budget two strictly beats every other budget for both shapes. -/
theorem mi50Stochastic_optimal (i : Fin 15) : i ≠ 1 →
    mi50Rate mi50Stochastic fairTreeReward i < mi50Rate mi50Stochastic fairTreeReward 1 ∧
    mi50Rate mi50Stochastic fairChainReward i < mi50Rate mi50Stochastic fairChainReward 1 := by
  fin_cases i <;> norm_num [mi50Rate, mi50Stochastic, fairTreeReward, fairChainReward, Nat.min_def]

/-- At budget two the fork-to-chain rate ratio is eight sevenths for any shared positive price. -/
theorem mi50_two_ratio (c : ℚ) (hc : 0 < c) :
    (fairTreeReward 2 / c) / (fairChainReward 2 / c) = 8 / 7 := by
  rw [div_div_div_cancel_right₀ hc.ne']
  norm_num [fairTreeReward, fairChainReward]

/-- The two-node fork gains strictly up to overhead equal to one seventh of its baseline price. -/
theorem mi50_two_headroom (c h : ℚ) (hc : 0 < c) (hh : 0 < c + h) :
    fairChainReward 2 / c < fairTreeReward 2 / (c + h) ↔ h < c / 7 := by
  rw [div_lt_div_iff₀ hc hh, show fairChainReward 2 = 7 / 4 by norm_num [fairChainReward],
    show fairTreeReward 2 = 2 by norm_num [fairTreeReward]]
  constructor <;> intro hi <;> linarith

/-- At the two recorded budget-two prices, the fork and chain tie at the exact overhead limits. -/
theorem mi50_two_ties :
    fairTreeReward 2 / ((mi50Greedy 1 : ℚ) + 38657 / 7) = mi50Rate mi50Greedy fairChainReward 1 ∧
    fairTreeReward 2 / ((mi50Stochastic 1 : ℚ) + 38758 / 7) =
      mi50Rate mi50Stochastic fairChainReward 1 := by
  norm_num [mi50Rate, mi50Greedy, mi50Stochastic, fairTreeReward, fairChainReward]

/-- Live widths with measured grouped-kernel components on SM86 TP2. -/
inductive SM86Width where
  | m1 | m4 | m8 | m16
  deriving DecidableEq

/-- Number of live rows, including the condition, at each measured component width. -/
def SM86Width.rows : SM86Width → ℕ
  | .m1 => 1
  | .m4 => 4
  | .m8 => 8
  | .m16 => 16

/-- Grouped GDN, QSA, and HCFFN component times in integer tenths of a microsecond. -/
def sm86Components : SM86Width → ℕ × ℕ × ℕ
  | .m1 => (1311, 1198, 2222)
  | .m4 => (1812, 1536, 2796)
  | .m8 => (3052, 2437, 3891)
  | .m16 => (5663, 4280, 6052)

/-- Compute proxy in microseconds for 36 GDN layers, 12 QSA layers, and 48 FFN stages. -/
def sm86Proxy (w : SM86Width) : ℚ :=
  let (g, q, f) := sm86Components w
  ((36 * g + 12 * q + 48 * f : ℕ) : ℚ) / 10

/-- Exact 48-layer component-proxy totals in width order. -/
theorem sm86_proxy_totals :
    sm86Proxy .m1 = 84114 / 5 ∧ sm86Proxy .m4 = 108936 / 5 ∧
      sm86Proxy .m8 = 162942 / 5 ∧ sm86Proxy .m16 = 272862 / 5 := by
  norm_num [sm86Proxy, sm86Components]

/-- At eight live rows the common component price yields an exact tree/chain rate ratio. -/
theorem sm86_width8_ratio :
    (fairTreeReward 7 / sm86Proxy .m8) / (fairChainReward 7 / sm86Proxy .m8) = 80 / 51 := by
  norm_num [fairTreeReward, fairChainReward, sm86Proxy, sm86Components]

/-- Exact extra time in microseconds that the eight-row fork can spend and still beat its chain. -/
theorem sm86_width8_margin (h : ℚ) (hh : 0 < sm86Proxy .m8 + h) :
    fairChainReward 7 / sm86Proxy .m8 < fairTreeReward 7 / (sm86Proxy .m8 + h) ↔
      h < 1575106 / 85 := by
  rw [div_lt_div_iff₀ (by rw [sm86_proxy_totals.2.2.1]; norm_num : 0 < sm86Proxy .m8) hh, sm86_proxy_totals.2.2.1,
    show fairChainReward 7 = 255 / 128 by norm_num [fairChainReward],
    show fairTreeReward 7 = 25 / 8 by norm_num [fairTreeReward]]
  constructor <;> intro hi <;> linarith

/-- Width four uniquely maximizes fair tree throughput at the four measured component proxies. -/
theorem sm86_width4_optimal (w : SM86Width) : w ≠ .m4 →
    fairTreeReward (w.rows - 1) / sm86Proxy w < fairTreeReward 3 / sm86Proxy .m4 := by
  cases w <;> norm_num [SM86Width.rows, sm86Proxy, sm86Components, fairTreeReward]

/-- The three SM86 widths priced by the separate UD-IQ1_S 85% roofline model. -/
inductive RooflineWidth where
  | m1 | m8 | m16
  deriving DecidableEq

/-- The live width and target microseconds for a UD-IQ1_S roofline point. -/
def sm86Roofline85 : RooflineWidth → ℕ × ℕ
  | .m1 => (1, 7250)
  | .m8 => (8, 12600)
  | .m16 => (16, 17980)

/-- Fair tree rate in eligible rows per microsecond under the UD-IQ1_S model. -/
def sm86RooflineRate (w : RooflineWidth) : ℚ :=
  let (m, t) := sm86Roofline85 w
  fairTreeReward (m - 1) / t

/-- Width eight uniquely maximizes the tree rate at the three 85% roofline targets. -/
theorem sm86_roofline_width8_optimal (w : RooflineWidth) : w ≠ .m8 →
    sm86RooflineRate w < sm86RooflineRate .m8 := by
  cases w <;> norm_num [sm86RooflineRate, sm86Roofline85, fairTreeReward]

/-- On gfx1100 the fair tree's gain from six to eight rows gives an exact threshold on measured time. -/
theorem gfx1100_width_threshold (t6 t8 : ℚ) (h6 : 0 < t6) (h8 : 0 < t8) :
    (25 / 8) / t8 > (11 / 4) / t6 ↔ t8 / t6 < 25 / 22 := by
  rw [gt_iff_lt, div_lt_div_iff₀ h6 h8, div_lt_iff₀ h6]
  constructor <;> intro hi <;> linarith

/-- Ten consecutive expert IDs starting at any admissible offset in the bank of 512. -/
def routeBlock (start : Fin 503) : Finset (Fin 512) :=
  Finset.univ.image fun i : Fin 10 => (⟨start.val + i.val, by omega⟩ : Fin 512)

/-- From IDs 0–9 the rows selecting 2–11 and 10–19 add two and ten experts respectively.
At the specified marginal prices the first row improves throughput and the second loses. -/
theorem routing_example :
    let base := routeBlock 0
    let near := routeBlock 2
    let far := routeBlock 10
    let rate := fun deltaU : ℕ => (2 + 1 / 5 : ℚ) / (10 + (1 / 4 + (1 / 8) * deltaU))
    base.card = 10 ∧ near.card = 10 ∧ far.card = 10 ∧
      (near \ base).card = 2 ∧ (far \ base).card = 10 ∧
      2 / 10 < rate (near \ base).card ∧ rate (far \ base).card < 2 / 10 := by
  dsimp only
  have hnear : (routeBlock 2 \ routeBlock 0).card = 2 := by decide
  have hfar : (routeBlock 10 \ routeBlock 0).card = 10 := by decide
  refine ⟨by decide, by decide, by decide, hnear, hfar, ?_, ?_⟩
  · rw [hnear]
    norm_num
  · rw [hfar]
    norm_num

/-- At phase seven the delayed tree wins for any positive baseline and flush prices. -/
theorem phase7_rate (t f : ℚ) (ht : 0 < t) (hf : 0 < f) :
    3 / (t + f) > (14 / 5) / (t + 3 * f) := by
  rw [gt_iff_lt, div_lt_div_iff₀ (by positivity) (by positivity)]
  linarith

/-- At phase six the delayed tree wins precisely when baseline time exceeds 27 flush prices. -/
theorem phase6_rate (t f : ℚ) (ht : 0 < t) (hf : 0 < f) :
    3 / (t + 3 * f) > (14 / 5) / (t + f) ↔ t > 27 * f := by
  rw [gt_iff_lt, div_lt_div_iff₀ (by positivity) (by positivity)]
  constructor <;> intro hi <;> linarith

end MLResearch.MTPTileAndThroughput
