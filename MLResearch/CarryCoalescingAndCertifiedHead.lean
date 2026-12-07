/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.DistributedSamplingAndVocabBounds
import MLResearch.LosslessWeightEntropyAndAllocation
import MLResearch.MoEPrefetchAndExactSuperaccumulators
import MLResearch.QSAExactDeadWorkAndSchedule
import MLResearch.QSAExactIEEEUnderflowAndAbsorption
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.MeasureTheory.Measure.Prod

/-!
# Speculative carry coalescing and certified head decisions

Chunk steps include their frozen operands and original rounding operations. The order
on carries must distinguish observable words on the reachable domain. Score keys use
decoded values and break ties by global ID. Returned score words are separate payloads.
The concrete binary32 examples use finite operands and round to nearest, ties to even.
-/

namespace MLResearch.CarryCoalescingAndCertifiedHead

open Finset
open scoped RealInnerProductSpace
open DistributedSamplingAndVocabBounds (winnerKey tokenKey)
open QSAExactIEEEUnderflowAndAbsorption (roundF32InBinade ulp32)
open MoEPrefetchAndExactSuperaccumulators (roundBinary32)

variable {α β : Type*}

/-- Apply a chunk's steps in execution order. -/
def run (fs : List (α → α)) (x : α) : α := fs.foldl (fun a f => f a) x

/-- Chunk boundaries preserve the serial evaluation order, including empty chunks. -/
theorem serial_chunks_flatten (cs : List (List (α → α))) (x : α) :
    cs.foldl (fun a c => run c a) x = run cs.flatten x := by
  induction cs generalizing x with
  | nil => rfl
  | cons c cs ih =>
    rw [List.foldl_cons, ih]
    simp only [List.flatten_cons, run, List.foldl_append]

/-- Composition in execution order preserves monotonicity. -/
theorem chunk_monotone [Preorder α] (fs : List (α → α)) (h : ∀ f ∈ fs, Monotone f) :
    Monotone (run fs) := by
  induction fs with
  | nil => exact monotone_id
  | cons f fs ih =>
    exact (ih (fun g hg => h g (List.mem_cons_of_mem _ hg))).comp (h f List.mem_cons_self)

/-- Equal endpoint outputs force the same output throughout the closed interval. -/
theorem monotone_endpoint_coalesces [Preorder α] [PartialOrder β] {F : α → β}
    (h : Monotone F) {l u : α} (heq : F l = F u) (x : α) (hx : x ∈ Set.Icc l u) :
    F x = F l :=
  le_antisymm ((h hx.2).trans heq.ge) (h hx.1)

/-- A hit returns the cached lower output. A miss runs the original chunk. -/
def guarded [LinearOrder α] (F : α → α) (l u a b x : α) : α :=
  if l ≤ x ∧ x ≤ u ∧ a = b then a else F x

/-- Exact endpoint caches yield the serial word for every incoming carry. -/
theorem guarded_chunk_eq_serial [LinearOrder α] {F : α → α} (h : Monotone F)
    (l u a b x : α) (ha : a = F l) (hb : b = F u) : guarded F l u a b x = F x := by
  subst a b
  unfold guarded
  split
  · next hit => exact (monotone_endpoint_coalesces h hit.2.2 x ⟨hit.1, hit.2.1⟩).symm
  · rfl

/-- An interval prediction with the two outputs cached for these exact steps. -/
structure ChunkPlan (α : Type*) [LinearOrder α] where
  /-- Frozen step functions in their serial execution order. -/
  steps : List (α → α)
  /-- Predicted lower input endpoint. -/
  lo : α
  /-- Predicted upper input endpoint. -/
  hi : α
  /-- Serial chunk output cached at the lower endpoint. -/
  lowerOut : α
  /-- Serial chunk output cached at the upper endpoint. -/
  upperOut : α
  /-- The lower cache belongs to these frozen steps. -/
  lower_exact : lowerOut = run steps lo
  /-- The upper cache belongs to these frozen steps. -/
  upper_exact : upperOut = run steps hi
  /-- Each step preserves the carry order on the modeled domain. -/
  mono : ∀ f ∈ steps, Monotone f

/-- Apply the guard to the actual incoming word. -/
def ChunkPlan.apply [LinearOrder α] (p : ChunkPlan α) (x : α) : α :=
  guarded (run p.steps) p.lo p.hi p.lowerOut p.upperOut x

/-- Every speculative prefix agrees at its boundary with the flattened serial fold. -/
theorem speculative_chain_prefix_exact [LinearOrder α] (plans : List (ChunkPlan α))
    (x : α) (n : ℕ) :
    (plans.take n).foldl (fun a p => p.apply a) x =
      run (((plans.take n).map ChunkPlan.steps).flatten) x := by
  generalize plans.take n = ps
  induction ps generalizing x with
  | nil => rfl
  | cons p ps ih =>
    simp only [List.foldl_cons, List.map_cons, List.flatten_cons, run, List.foldl_append] at *
    rw [ih, ChunkPlan.apply, guarded_chunk_eq_serial (chunk_monotone _ p.mono) _ _ _ _ _
      p.lower_exact p.upper_exact]
    rfl

/-- Decode the sign and magnitude fields of a finite binary32 word, including both zeros. -/
def finiteValue (bits : ℕ) : ℚ :=
  let magnitude := MoERouterTilingAndSubspace.binary32Units (bits % 2 ^ 31)
  (if bits < 2 ^ 31 then (magnitude : ℚ) else -(magnitude : ℚ)) / 2 ^ 149

/-- Pack the RN-even result in binade 24, where the fraction field counts steps of two. -/
noncomputable def binade24Word (s : ℝ) : ℕ :=
  0x4b800000 + ⌊(roundF32InBinade 24 s - 2 ^ 24) / 2⌋₊

private theorem binade24_round (x : ℝ) (hx : x ∈ Set.Icc 0 1) :
    roundF32InBinade 24 (2 ^ 24 + x) = 2 ^ 24 := by
  rcases hx.2.lt_or_eq with h | h
  · apply QSAExactIEEEUnderflowAndAbsorption.roundF32_add_eq_of_absorbed
    · exact ⟨by norm_num, hx.1, by simpa [QSAExactIEEEUnderflowAndAbsorption.halfUlp32] using h⟩
    · exact ⟨8388608, by norm_num [ulp32]⟩
  · subst x
    unfold roundF32InBinade
    change ((if _ then _ else _ : ℤ) : ℝ) * ulp32 24 = _
    norm_num [ulp32]

/-- The closed real plateau includes the even midpoint and both input zero encodings.
The immediately following input word produces the next positive normal output word. -/
theorem binary32_add_two_pow24_closed_plateau :
    (∀ x ∈ Set.Icc (0 : ℝ) 1, roundF32InBinade 24 (2 ^ 24 + x) = 2 ^ 24) ∧
    (∀ w < 2 ^ 32, (finiteValue w : ℝ) ∈ Set.Icc 0 1 →
      binade24Word (2 ^ 24 + finiteValue w) = 0x4b800000) ∧
    finiteValue 0 = 0 ∧ finiteValue 0x80000000 = 0 ∧ finiteValue 0x3f800000 = 1 ∧
    finiteValue 0x3f800001 = 1 + 1 / 2 ^ 23 ∧
    binade24Word (2 ^ 24 + finiteValue 0x3f800001) = 0x4b800001 := by
  have nextValue : finiteValue 0x3f800001 = 1 + 1 / 2 ^ 23 := by decide +kernel
  refine ⟨binade24_round, fun w _ hw => by simp [binade24Word, binade24_round _ hw],
    by decide +kernel, by decide +kernel, by decide +kernel, nextValue, ?_⟩
  have nextRound : roundF32InBinade 24 (2 ^ 24 + (1 + 1 / 2 ^ 23)) = 16777218 := by
    unfold roundF32InBinade
    change ((if _ then _ else _ : ℤ) : ℝ) * ulp32 24 = _
    norm_num [ulp32]
  simp only [nextValue, Rat.cast_add, Rat.cast_div, Rat.cast_pow, Rat.cast_ofNat,
    Rat.cast_one, binade24Word, nextRound]
  norm_num

/-! ## Directory and temporal bounds for native scores -/

/-- Each coordinate belongs to its own block in the dependent product. -/
abbrev Block (n : ℕ) := EuclideanSpace ℝ (Fin n)

private theorem block_residual {n : ℕ} (d h : Block n) (r : Fin n → ℝ)
    (hr : ∀ i, |d i| ≤ r i) :
    |⟪d, h⟫| ≤ min (‖d‖ * ‖h‖) (∑ i, r i * |h i|) := by
  refine le_min (abs_real_inner_le_norm ..) ?_
  rw [PiLp.inner_apply]
  refine (abs_sum_le_sum_abs ..).trans (sum_le_sum fun i _ => ?_)
  rw [Real.inner_apply, abs_mul]
  exact mul_le_mul_of_nonneg_right (hr i) (abs_nonneg _)

/-- Bound each block's residual by both a Euclidean and a coordinate certificate,
then add the native arithmetic error and retain the original bias. -/
theorem hybrid_block_native_enclosure {G : ℕ} {d : Fin G → ℕ}
    (w c h : (g : Fin G) → Block (d g)) (r : (g : Fin G) → Fin (d g) → ℝ)
    (b z E : ℝ) (native : |z - (b + ∑ g, ⟪w g, h g⟫)| ≤ E)
    (radius : ∀ g i, |w g i - c g i| ≤ r g i) :
    |z - (b + ∑ g, ⟪c g, h g⟫)| ≤ E +
      ∑ g, min (‖w g - c g‖ * ‖h g‖) (∑ i, r g i * |h g i|) := by
  have split : z - (b + ∑ g, ⟪c g, h g⟫) =
      (z - (b + ∑ g, ⟪w g, h g⟫)) + ∑ g, ⟪w g - c g, h g⟫ := by
    simp_rw [inner_sub_left, sum_sub_distrib]
    ring
  rw [split]
  exact (abs_add_le ..).trans (add_le_add native ((abs_sum_le_sum_abs ..).trans
    (sum_le_sum fun g _ => block_residual _ _ _ (radius g))))

/-- A previous upper score can replace the previous native word. Both native error
allowances enter because the reference row and bias are shared across the two steps. -/
theorem temporal_native_upper {X : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    (w h prev : X) (b z old upper E Eold : ℝ)
    (now : |z - (b + ⟪w, h⟫)| ≤ E) (before : |old - (b + ⟪w, prev⟫)| ≤ Eold)
    (stored : old ≤ upper) : z ≤ upper + ‖w‖ * ‖h - prev‖ + E + Eold := by
  have bound := (le_abs_self _).trans (abs_real_inner_le_norm w (h - prev))
  rw [inner_sub_right] at bound
  linarith [(abs_le.mp now).2, (abs_le.mp before).1]

/-- The common tile directory bounds each member before a row fetch. A second sound
upper bound, for example the temporal certificate, can tighten the directory bound. -/
theorem directory_tile_native_upper {G : ℕ} {d : Fin G → ℕ} (T : Finset ℕ)
    (w : ℕ → (g : Fin G) → Block (d g)) (c h : (g : Fin G) → Block (d g))
    (ρ : Fin G → ℝ) (r : (g : Fin G) → Fin (d g) → ℝ) (b z E : ℕ → ℝ)
    (bT ET time : ℝ) (native : ∀ v ∈ T, |z v - (b v + ∑ g, ⟪w v g, h g⟫)| ≤ E v)
    (bias : ∀ v ∈ T, b v ≤ bT) (err : ∀ v ∈ T, E v ≤ ET)
    (ball : ∀ v ∈ T, ∀ g, ‖w v g - c g‖ ≤ ρ g)
    (box : ∀ v ∈ T, ∀ g i, |w v g i - c g i| ≤ r g i)
    (temporal : ∀ v ∈ T, z v ≤ time) (v : ℕ) (hv : v ∈ T) :
    z v ≤ min (bT + ∑ g, ⟪c g, h g⟫ + ET +
      ∑ g, min (ρ g * ‖h g‖) (∑ i, r g i * |h g i|)) time := by
  apply le_min _ (temporal v hv)
  have bound := (abs_le.mp (hybrid_block_native_enclosure (w v) c h r _ _ _
    (native v hv) (box v hv))).2
  have major := sum_le_sum (s := univ) fun g _ =>
    min_le_min (mul_le_mul_of_nonneg_right (ball v hv g) (norm_nonneg (h g)))
      (le_refl (∑ i, r g i * |h g i|))
  linarith [bias v hv, err v hv]

/-! ## Ordered decisions and full-word observability -/

/-- Descending keys keep equal scores in ascending global-ID order. -/
noncomputable def orderedKeys (D : Finset ℕ) (s : ℕ → ℝ) : List winnerKey :=
  (D.image fun v => tokenKey (s v) v).sort (· ≥ ·)

/-- Recover the original word associated with the winning ID. -/
def record {W : Type*} (word : ℕ → W) (key : winnerKey) : ℕ × W :=
  let i := OrderDual.ofDual (ofLex key).2
  (i, word i)

private theorem sorted_cut {K : Type*} [LinearOrder K] (D V : Finset K) (sub : D ⊆ V)
    (k : ℕ) (size : k ≤ D.card) (q : K)
    (last : ((D.sort (· ≥ ·)).take k).getLast? = some q)
    (cut : ∀ b ∈ V, b ∉ D → b < q) :
    (V.sort (· ≥ ·)).take k = (D.sort (· ≥ ·)).take k := by
  classical
  let front := (D.sort (· ≥ ·)).take k
  let rest := (V \ front.toFinset).sort (· ≥ ·)
  have inside : front.toFinset ⊆ V := fun _ ha =>
    sub ((mem_sort _).mp (List.mem_of_mem_take (List.mem_toFinset.mp ha)))
  have allKeys : (front ++ rest).toFinset = V := by
    simpa [rest, List.toFinset_append] using Finset.union_sdiff_of_subset inside
  have nodup : (front ++ rest).Nodup := by
    refine List.nodup_append.mpr ⟨(D.sort_nodup _).take, sort_nodup .., ?_⟩
    rintro a ha b hb rfl
    exact ((mem_sdiff.mp ((mem_sort _).mp hb)).2 (List.mem_toFinset.mpr ha)).elim
  have sorted : (front ++ rest).Pairwise (· ≥ ·) := by
    refine List.pairwise_append.mpr ⟨(D.pairwise_sort _).take, pairwise_sort .., ?_⟩
    intro a ha b hb
    obtain ⟨hv, hout⟩ := mem_sdiff.mp ((mem_sort _).mp hb)
    by_cases hD : b ∈ D
    · have split := List.take_append_drop k (D.sort (· ≥ ·))
      have mem := (mem_sort (· ≥ ·)).mpr hD
      rw [← split, List.mem_append] at mem
      exact (List.pairwise_append.mp (split.symm ▸ D.pairwise_sort (· ≥ ·))).2.2 a ha b
        (mem.resolve_left fun h => hout (List.mem_toFinset.mpr h))
    · have hq := ((D.pairwise_sort (· ≥ ·)).take (i := k)).rel_getLast ha
      rw [List.getLast_of_mem_getLast? last] at hq
      exact (cut b hv hD).le.trans hq
  have eqn := (List.toFinset_sort (· ≥ ·) nodup).2 sorted
  rw [allKeys] at eqn
  have len : front.length = k := by simp [front, min_eq_left size]
  rw [eqn, ← len, List.take_left, len]

/-- A covering tile for each unseen row supplies an upper score and its least ID.
A strict comparison to the last retained key preserves the ordered records. -/
theorem ordered_topk_of_directory_cut {W : Type*} {J : Type*} (D V : Finset ℕ)
    (s : ℕ → ℝ) (word : ℕ → W) (tile : J → Finset ℕ) (U : J → ℝ)
    (sub : D ⊆ V) (k : ℕ) (size : k ≤ D.card) (q : winnerKey)
    (last : ((orderedKeys D s).take k).getLast? = some q)
    (cover : ∀ v ∈ V, v ∉ D → ∃ j, v ∈ tile j)
    (bound : ∀ j, ∀ v ∈ tile j, s v ≤ U j)
    (cut : ∀ j (hj : (tile j).Nonempty), tokenKey (U j) ((tile j).min' hj) < q) :
    ((orderedKeys V s).take k).map (record word) =
      ((orderedKeys D s).take k).map (record word) := by
  classical
  let key := fun v => tokenKey (s v) v
  have inj : Function.Injective key := fun _ _ h =>
    congrArg (fun x : winnerKey => OrderDual.ofDual (ofLex x).2) h
  apply congrArg (List.map (record word))
  apply sorted_cut (D.image key) (V.image key) (image_subset_image sub) k
    (by rwa [card_image_of_injective _ inj]) q last
  intro b hb hD
  obtain ⟨v, hv, rfl⟩ := mem_image.mp hb
  obtain ⟨j, hj⟩ := cover v hv fun h => hD (mem_image_of_mem key h)
  apply lt_of_le_of_lt _ (cut j ⟨v, hj⟩)
  apply Prod.Lex.toLex_le_toLex.mpr
  rcases (bound j v hj).lt_or_eq with h | h
  · exact Or.inl h
  · exact Or.inr ⟨h, min'_le _ _ hj⟩

/-- A one-record decision returns the incumbent ID with its original score word. -/
theorem greedy_of_directory_cut {W J : Type*} (D V : Finset ℕ) (s : ℕ → ℝ)
    (word : ℕ → W) (tile : J → Finset ℕ) (U : J → ℝ) (sub : D ⊆ V)
    (i : ℕ) (hi : i ∈ D) (first : (orderedKeys D s).head? = some (tokenKey (s i) i))
    (cover : ∀ v ∈ V, v ∉ D → ∃ j, v ∈ tile j) (bound : ∀ j, ∀ v ∈ tile j, s v ≤ U j)
    (cut : ∀ j (hj : (tile j).Nonempty), tokenKey (U j) ((tile j).min' hj) < tokenKey (s i) i) :
    ((orderedKeys V s).take 1).map (record word) = [(i, word i)] := by
  have one : (orderedKeys D s).take 1 = [tokenKey (s i) i] := by simp [List.take_one, first]
  rw [ordered_topk_of_directory_cut D V s word tile U sub 1 (card_pos.mpr ⟨i, hi⟩) _
    (by simp [one]) cover bound cut, one]
  rfl

/-- Freeze the noise per global ID and round the perturbed score before comparing keys.
The tile noise bound may be the maximum of those same frozen draws. -/
theorem frozen_gumbel_directory_winner {W J : Type*} (D V : Finset ℕ) (z noise : ℕ → ℝ)
    (R : ℝ → ℝ) (mono : Monotone R) (word : ℕ → W) (tile : J → Finset ℕ)
    (U G : J → ℝ) (sub : D ⊆ V) (i : ℕ) (hi : i ∈ D) :
    let s := fun v => R (z v + noise v)
    (orderedKeys D s).head? = some (tokenKey (s i) i) →
    (∀ v ∈ V, v ∉ D → ∃ j, v ∈ tile j) →
    (∀ j, ∀ v ∈ tile j, z v ≤ U j ∧ noise v ≤ G j) →
    (∀ j (hj : (tile j).Nonempty),
      tokenKey (R (U j + G j)) ((tile j).min' hj) < tokenKey (s i) i) →
    ((orderedKeys V s).take 1).map (record word) = [(i, word i)] := by
  intro s first cover bounds cut
  exact greedy_of_directory_cut D V s word tile _ sub i hi first cover
    (fun j v hv => mono (add_le_add (bounds j v hv).1 (bounds j v hv).2)) cut

-- A strictly lower unrounded perturbed score ties after RN addition. ID zero wins.
example :
    let incumbent : ℚ := 2 ^ 24
    let unseen : ℚ := (2 ^ 24 - 1) + 3/4
    unseen < incumbent ∧ roundBinary32 unseen = roundBinary32 incumbent ∧
    tokenKey (roundBinary32 incumbent : ℝ) 1 < tokenKey (roundBinary32 unseen : ℝ) 0 := by
  intro incumbent unseen
  have tie : roundBinary32 unseen = roundBinary32 incumbent := by decide +kernel
  refine ⟨by norm_num [unseen, incumbent], tie, Prod.Lex.toLex_lt_toLex.mpr (Or.inr ⟨?_, by decide⟩)⟩
  exact congrArg Rat.cast tie.symm

/-- A fixed full vector answers every feasible execution exactly iff the image at
each coordinate is a singleton. Nonemptiness supplies a common representative. -/
theorem full_logits_exact_iff_unique_completion {Exec V W : Type*} (A : Set Exec)
    (feasible : A.Nonempty) (word : Exec → V → W) :
    (∃ out : V → W, ∀ a ∈ A, word a = out) ↔
      ∀ v, ∃ w, (fun a => word a v) '' A = {w} := by
  constructor
  · rintro ⟨out, h⟩ v
    obtain ⟨a, ha⟩ := feasible
    refine ⟨out v, Set.ext fun u => ?_⟩
    constructor
    · rintro ⟨e, he, rfl⟩
      exact congrFun (h e he) v
    · rintro rfl
      exact ⟨a, ha, congrFun (h a ha) v⟩
  · intro h
    obtain ⟨a, ha⟩ := feasible
    refine ⟨word a, fun e he => funext fun v => ?_⟩
    obtain ⟨w, hw⟩ := h v
    have atRow (y) (hy : y ∈ A) : word y v = w :=
      Set.mem_singleton_iff.mp (hw ▸ Set.mem_image_of_mem (fun x => word x v) hy)
    exact (atRow e he).trans (atRow a ha).symm

-- The first row word and the skipped row's enclosure are the entire observation.
-- Both adjacent completions satisfy it and disagree on the requested full vector.
example :
    let first : Fin 2 → ℕ := ![0, 0x3f800000]
    let second : Fin 2 → ℕ := ![0, 0x3f800001]
    let observed := fun row : Fin 2 → ℕ => (row 0, decide (0x3f800000 ≤ row 1 ∧ row 1 ≤ 0x3f800001))
    observed first = observed second ∧ (observed first).2 = true ∧
      ¬ ∃ out, ∀ row ∈ ({first, second} : Set (Fin 2 → ℕ)), row = out := by
  intro first second observed
  refine ⟨by decide, by decide, ?_⟩
  rintro ⟨out, h⟩
  have clash := congrFun ((h first (by simp)).trans (h second (by simp)).symm) (1 : Fin 2)
  exact (by decide : first 1 ≠ second 1) clash

/-! ## Realized work and critical path -/

/-- Each Boolean records the outcome of the guard on the actual incoming word. -/
def replayWork (hits : List Bool) (L : ℕ) : ℕ :=
  (hits.map fun hit => if hit then 0 else L).sum

private theorem replay_count (hits : List Bool) (L : ℕ) :
    replayWork hits L = (hits.length - hits.count true) * L := by
  have count : hits.count true + hits.count false = hits.length := by
    induction hits with
    | nil => rfl
    | cons h t ih => cases h <;> simp <;> omega
  rw [show hits.length - hits.count true = hits.count false by omega]
  clear count
  induction hits with
  | nil => simp [replayWork]
  | cons h t ih =>
    cases h <;> simp_all [replayWork, Nat.add_mul, Nat.add_comm]

/-- Two endpoint passes plus charged misses give the exact work and per-chunk average. -/
theorem speculative_work_exact (hits : List Bool) (L : ℕ) (nonempty : hits ≠ []) :
    let C := hits.length
    let H := hits.count true
    let p := (H : ℚ) / C
    let W := 2 * C * L + replayWork hits L
    W = (3 * C - H) * L ∧ (W : ℚ) = (3 - p) * C * L ∧ (W : ℚ) / C = (3 - p) * L := by
  intro C H p W
  have h : H ≤ C := List.count_le_length
  have pos : 0 < C := List.length_pos_iff.mpr nonempty
  have c0 : (C : ℚ) ≠ 0 := by positivity
  have w : W = (2 * C + (C - H)) * L := by
    simp [W, C, H, replay_count, add_mul]
  have eqQ : (W : ℚ) = (3 - p) * C * L := by
    rw [w]
    push_cast [Nat.cast_sub h]
    dsimp [p]
    field_simp
    ring
  refine ⟨by rw [w, show 2 * C + (C - H) = 3 * C - H by omega], eqQ, ?_⟩
  rw [eqQ]
  field_simp

/-- Independent lanes overlap the endpoint passes. Shared lanes serialize them. -/
def endpointSpan (independent : Bool) (L : ℕ) : ℕ :=
  if independent then max L L else L + L

/-- The barrier, serial replays and charged overhead give the stated span.
The capacity inequality gives a separate lower bound on any finite-lane schedule. -/
theorem two_phase_schedule_span (hits : List Bool) (L V : ℕ) (independent : Bool) :
    let C := hits.length
    let M := C - hits.count true
    let a : ℕ := if independent then 1 else 2
    endpointSpan independent L + replayWork hits L + V = a * L + M * L + V ∧
    ∀ P t : ℕ, 0 < P → 2 * C * L + replayWork hits L ≤ t * P →
      MTPTileAndThroughput.passes (2 * C * L + M * L) P ≤ t := by
  dsimp only
  rw [replay_count]
  constructor
  · cases independent <;> simp [endpointSpan, two_mul]
  · intro P t pos cap
    exact (MTPTileAndThroughput.passes_le_iff _ _ _ pos).mpr cap

/-- Strict break-even, expressed in work, rational hit rate and attainable integer hits.
Natural division gives the floor of the overhead in chunk units. -/
theorem strict_latency_crossover (C H L a V : ℕ) (hc : 0 < C) (hl : 0 < L) (hh : H ≤ C) :
    let S := a * L + (C - H) * L + V
    (S < C * L ↔ a * L + V < H * L) ∧
    (S < C * L ↔ (a : ℚ) / C + V / ((C : ℚ) * L) < H / (C : ℚ)) ∧
    (S < C * L ↔ a + V / L + 1 ≤ H) ∧
    (2 * 16 + (8 - 2) * 16 = 8 * 16 ∧ 2 * 16 + (8 - 3) * 16 = 112 ∧ 112 < (128 : ℕ)) := by
  intro S
  have split := congrArg (· * L) (Nat.sub_add_cancel hh)
  rw [Nat.add_mul] at split
  have work : S < C * L ↔ a * L + V < H * L := by dsimp [S]; omega
  have c : (0 : ℚ) < C := by exact_mod_cast hc
  have l : (0 : ℚ) < L := by exact_mod_cast hl
  refine ⟨work, work.trans ?_, work.trans ?_, by decide⟩
  · have conv : (a * L + V < H * L) ↔ (a : ℚ) * L + V < (H : ℚ) * L := by norm_cast
    rw [conv]
    field_simp
  · rw [← Nat.div_lt_iff_lt_mul hl, Nat.mul_comm a L, Nat.mul_add_div hl]
    omega

/-- Each local predicate reads only the initial word or a predecessor's cached output. -/
def validates [LinearOrder α] (x : α) : List (ChunkPlan α) → Prop
  | [] => True
  | p :: ps => p.lowerOut = p.upperOut ∧ x ∈ Set.Icc p.lo p.hi ∧ validates p.lowerOut ps

/-- Parallel validation certifies every serial boundary. With independent endpoints
and one local-predicate tick, a binary reduction of minimum depth gives the span. -/
theorem all_hit_parallel_validation [LinearOrder α] (ps : List (ChunkPlan α)) (x : α)
    (L : ℕ) (uniform : ∀ p ∈ ps, p.steps.length = L) (valid : validates x ps) (nonempty : ps ≠ []) :
    ps.scanl (fun a p => run p.steps a) x = x :: ps.map ChunkPlan.lowerOut ∧
    IsLeast {t : ℕ | ∃ depth, ps.length ≤ 2 ^ depth ∧
      ∀ p ∈ ps, p.steps.length + 1 + depth ≤ t}
      (L + 1 + Nat.clog 2 ps.length) := by
  refine ⟨?_, ⟨_, Nat.le_pow_clog (by decide) _, fun p hp => by rw [uniform p hp]⟩, ?_⟩
  · clear nonempty uniform
    induction ps generalizing x with
    | nil => rfl
    | cons p ps ih =>
      obtain ⟨he, hx, tail⟩ := valid
      have boundary := monotone_endpoint_coalesces (chunk_monotone _ p.mono)
        (p.lower_exact.symm.trans (he.trans p.upper_exact)) x hx
      rw [List.scanl_cons, boundary, ← p.lower_exact, ih _ tail, List.map_cons]
  · rintro t ⟨d, capacity, doneBy⟩
    obtain ⟨p, hp⟩ := List.exists_mem_of_ne_nil ps nonempty
    have path := doneBy p hp
    rw [uniform p hp] at path
    exact (Nat.add_le_add_left ((Nat.clog_le_iff_le_pow (by decide)).mpr capacity) _).trans path

/-! ## Cold active-weight bytes -/

/-- Total bytes in the nine active-weight rows of the cold QFN ledger. -/
def coldBytes : ℕ := 6190890560

/-- Packed Q8_0 head, with one 34-byte block per 32 weights. -/
def headBytes : ℕ := 248320 * (2560 / 32) * 34

/-- Largest integer byte budget at 95 percent savings. -/
def headBudget : ℕ := headBytes / 20

/-- The nine-row ledger and the packed head yield the exact dense head share. -/
theorem qfn_cold_head_share :
    LosslessWeightEntropyAndAllocation.qfnActiveRows.length = 9 ∧
    (LosslessWeightEntropyAndAllocation.qfnActiveRows.map Prod.snd).sum = coldBytes ∧
    headBytes = 675430400 ∧ (headBytes : ℚ) / coldBytes = 2110720 / 19346533 := by
  exact ⟨LosslessWeightEntropyAndAllocation.qfn_active_and_bank_ledger.1,
    LosslessWeightEntropyAndAllocation.qfn_active_and_bank_ledger.2.2.1,
    by decide, by norm_num [headBytes, coldBytes]⟩

/-- The relative savings test has a sharp integer cutoff and exact ledger remainders. -/
theorem qfn_head_95_budget_iff (b : ℕ) :
    (95 / 100 ≤ 1 - (b : ℚ) / headBytes ↔ 20 * b ≤ headBytes) ∧
    (20 * b ≤ headBytes ↔ b ≤ 33771520) ∧ headBudget = 33771520 ∧
    headBytes - headBudget = 641658880 ∧ coldBytes - headBytes + headBudget = 5549231680 := by
  refine ⟨?_, by unfold headBytes; omega, by decide, by decide, by decide⟩
  have h : 20 * b ≤ headBytes ↔ 20 * (b : ℚ) ≤ headBytes := by norm_cast
  rw [h]
  norm_num [headBytes]
  constructor <;> intro hb <;> linarith

/-- Fixed-bandwidth byte speedups distinguish a cap on savings from a minimum saving. -/
theorem qfn_head_amdahl_exact (b : ℕ) :
    let speed := fun n : ℕ => (coldBytes : ℚ) / (coldBytes - headBytes + n : ℕ)
    speed headBudget = 19346533 / 17341349 ∧
    (1.1156 : ℚ) < speed headBudget ∧ speed headBudget < 1.1157 ∧
    (headBudget ≤ b → speed b ≤ speed headBudget) ∧
    (b ≤ headBudget → speed headBudget ≤ speed b ∧ speed b ≤ speed 0) ∧
    speed 0 = (6190890560 : ℚ) / 5515460160 := by
  intro speed
  have anti : Antitone speed := by
    intro i j h
    apply div_le_div_of_nonneg_left (by positivity)
    · norm_num [coldBytes, headBytes]
      positivity
    · exact_mod_cast Nat.add_le_add_left h _
  exact ⟨by norm_num [speed, coldBytes, headBudget, headBytes],
    by norm_num [speed, coldBytes, headBudget, headBytes],
    by norm_num [speed, coldBytes, headBudget, headBytes], fun h => anti h,
    fun h => ⟨anti h, anti (Nat.zero_le _)⟩, by norm_num [speed, coldBytes, headBytes]⟩

/-- Directory bytes plus opened clusters fit the budget through exactly 21 clusters. -/
theorem qfn_cluster_95_cutoff (n : ℕ) :
    let base := 512 * (2560 * 4 + 4) + 513 * 4
    let cluster := 485 * ((2560 / 32) * 34 + 4)
    let cost := fun opened => base + cluster * opened
    base = 5246980 ∧ cluster = 1321140 ∧ (cost n ≤ headBudget ↔ n ≤ 21) ∧
    cost 21 = 32990920 ∧ cost 22 = 34312060 ∧ headBudget - cost 21 = 780600 := by
  dsimp [headBudget, headBytes]
  omega

/-! ## Binary32 and screening counterexamples -/

/-- Pack an already rounded finite dyadic. Its reduced denominator is a power of two,
so the difference of the numerator and denominator bit positions is its binade.
Exact zero in these RN additions and cancellations is positive. -/
def packFinite (x : ℚ) : ℕ :=
  if x = 0 then 0 else
    let sign := if x < 0 then 2 ^ 31 else 0
    let e : ℤ := (x.num.natAbs.log2 : ℤ) - x.den.log2
    if e < -126 then sign + ⌊|x| * 2 ^ 149⌋₊
    else sign + (e + 127).toNat * 2 ^ 23 + (⌊|x| / (2 : ℚ) ^ (e - 23)⌋₊ - 2 ^ 23)

private theorem mono_on_pair {X Y : Type*} [LinearOrder X] [Preorder Y] {f : X → Y}
    {l u : X} (hu : l < u) (hf : f l ≤ f u) : MonotoneOn f {l, u} := by
  intro a ha b hb hab
  simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at ha hb
  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl
  · rfl
  · exact hf
  · exact (hu.not_ge hab).elim
  · rfl

/-- Adjacent carries coalesce under addition of the positive power and separate
under subtraction. Each rounded map preserves order on the witnessed inputs. -/
theorem adjacent_carries_sign_flip_misses :
    let l := finiteValue 0x4b7fffff
    let u := finiteValue 0x4b800000
    let add := fun x : ℚ => roundBinary32 (x + 2 ^ 24)
    let sub := fun x : ℚ => roundBinary32 (x - 2 ^ 24)
    0x4b7fffff + 1 = (0x4b800000 : ℕ) ∧ l = 2 ^ 24 - 1 ∧ u = 2 ^ 24 ∧
    packFinite (add l) = 0x4c000000 ∧ packFinite (add u) = 0x4c000000 ∧
    packFinite (sub l) = 0xbf800000 ∧ packFinite (sub u) = 0x00000000 ∧
    MonotoneOn add {l, u} ∧ MonotoneOn sub {l, u} ∧
    ∀ suffix : List (ℚ → ℚ), run suffix (add l) = run suffix (add u) := by
  dsimp only
  refine ⟨by decide, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel, by decide +kernel, mono_on_pair (by decide +kernel) (by decide +kernel),
    mono_on_pair (by decide +kernel) (by decide +kernel), fun fs => congrArg (run fs) ?_⟩
  decide +kernel

/-- The endpoint test on all intervals characterizes order-convex fibers.
Both order-preserving and order-reversing maps pass the test. -/
theorem endpoint_rule_iff_order_convex_fibers [LinearOrder α] [PartialOrder β] (F : α → β) :
    let rule := ∀ l u, F l = F u → ∀ x ∈ Set.Icc l u, F x = F l
    (rule ↔ ∀ y, Set.OrdConnected (F ⁻¹' {y})) ∧ ((Monotone F ∨ Antitone F) → rule) := by
  intro rule
  constructor
  · constructor
    · intro h y
      constructor
      intro l hl u hu x hx
      exact (h l u (hl.trans hu.symm) x hx).trans hl
    · intro h l u he x hx
      exact (h (F l)).out (show F l = F l from rfl) (show F u = F l from he.symm) hx
  · rintro (h | h) l u he x hx
    · exact monotone_endpoint_coalesces h he x hx
    · exact le_antisymm (h hx.1) (he ▸ h hx.2)

/-- Rounded fused evaluation of one minus the absolute carry has equal endpoints
and a different middle word. All three exact expressions are representable. -/
theorem nonmonotone_fma_false_hit :
    let F := fun x : ℚ => roundBinary32 ((-1) * |x| + 1)
    packFinite (F (-1)) = 0x00000000 ∧ packFinite (F 1) = 0x00000000 ∧
    packFinite (F 0) = 0x3f800000 ∧
    ¬ (∀ x ∈ Set.Icc (-1 : ℚ) 1, F x = F (-1)) := by
  intro F
  have middle : F 0 ≠ F (-1) := by decide +kernel
  exact ⟨by decide +kernel, by decide +kernel, by decide +kernel, fun h => middle (h 0 (by norm_num))⟩

/-- A complete packed one-bit plane already exceeds the entire head-read allowance. -/
theorem dense_one_bit_plane_exceeds_budget :
    let plane : ℕ := 248320 * 2560 / 8
    plane = 79462400 ∧ (plane : ℚ) / headBytes = 2 / 17 ∧
    (plane : ℚ) / headBudget = 40 / 17 ∧ headBudget < plane ∧
    (headBudget : ℚ) / plane = 425 / 1000 := by
  norm_num [headBudget, headBytes]

/-- Sort candidates by descending score and ascending ID, then take the requested prefix. -/
def rankedIDs [LinearOrder α] (k : ℕ) (ids : List ℕ) (score : ℕ → α) : List ℕ :=
  (ids.mergeSort fun i j => decide (score j < score i ∨ score i = score j ∧ i ≤ j)).take k

private theorem ranked_antitone [LinearOrder α] (s : ℕ → α) (h : Antitone s) :
    rankedIDs 10 (List.range 512) s = List.range 10 := by
  unfold rankedIDs
  rw [List.mergeSort_of_pairwise, List.take_range]
  · rfl
  · apply List.pairwise_lt_range.imp
    intro i j hij
    apply decide_eq_true
    exact (h hij.le).lt_or_eq.elim Or.inl fun he => Or.inr ⟨he.symm, hij.le⟩

/-- A binary32 left fold, rounding even the first addition to the zero accumulator. -/
def roundedSum (xs : List ℚ) : ℚ := xs.foldl (fun a x => roundBinary32 (a + x)) 0

/-- Inputs to the lane-zero warp reduction at strides 16, 8, 4, 2 and 1.
Every contributing lane at a stage has the corresponding stride bit clear. -/
private def warpSum (lane : ℕ → ℚ) : ℕ → ℕ → ℚ
  | 0, i => lane i
  | n + 1, i => roundBinary32 (warpSum lane n i + warpSum lane n (i + 2 ^ (4 - n)))

/-- Full-row exponential sum for 512 experts on eight 32-lane warps. -/
def routerSum (mass : ℕ → ℚ) : ℚ :=
  let lane := fun i => roundBinary32 (roundBinary32 (0 + mass i) + mass (i + 256))
  roundedSum ((List.range 8).map fun w => warpSum lane 5 (32 * w))

/-- The intermediate values exposed by a replay of the normalized top-ten router. -/
structure RouterTrace where
  /-- Sum of all 512 shifted exponential outputs. -/
  total : ℚ
  /-- Stored rounded reciprocal of the full sum. -/
  reciprocal : ℚ
  /-- Selected global IDs in decreasing probability order with lower-ID ties. -/
  ids : List ℕ
  /-- Serial rounded sum of the ten selected probabilities. -/
  selectedSum : ℚ
  /-- Packed binary32 result for each selected ID after normalization. -/
  weights : List ℕ

/-- Stored probabilities use reciprocal-then-multiply. The selected normalization
sums those probabilities in selection order and divides once per returned weight. -/
def routerTrace (mass : ℕ → ℚ) : RouterTrace :=
  let total := routerSum mass
  let invSum := if 0 < total then roundBinary32 (1 / total) else 0
  let prob := fun i => roundBinary32 (mass i * invSum)
  let ids := rankedIDs 10 (List.range 512) prob
  let selected := ids.map prob
  let ts := roundedSum selected
  ⟨total, invSum, ids, ts, selected.map fun p =>
    packFinite (if 0 < ts then roundBinary32 (p / ts) else p)⟩

/-- The two elementary-function words suffice to replay the pinned router. Both rows
return IDs zero through nine with zero logits, but every normalized weight differs. -/
theorem router_same_ids_and_selected_logits_different_words (expf : ℚ → ℚ)
    (zero : expf 0 = 1) (tail : expf (-256) = 0) :
    let rowA := fun _ : ℕ => (0 : ℚ)
    let rowB := fun i : ℕ => if i < 10 then (0 : ℚ) else -256
    let A := routerTrace (expf ∘ rowA)
    let B := routerTrace (expf ∘ rowB)
    A.ids = List.range 10 ∧ B.ids = List.range 10 ∧
    A.ids.map (packFinite ∘ rowA) = List.replicate 10 0 ∧
    B.ids.map (packFinite ∘ rowB) = List.replicate 10 0 ∧
    A.total = 512 ∧ B.total = 10 ∧ A.reciprocal = 1 / 512 ∧
    packFinite B.reciprocal = 0x3dcccccd ∧ A.selectedSum = 10 / 512 ∧
    packFinite B.selectedSum = 0x3f800001 ∧
    A.weights = List.replicate 10 0x3dcccccd ∧ B.weights = List.replicate 10 0x3dcccccb := by
  intro rowA rowB
  have ha : expf ∘ rowA = fun _ => 1 := funext fun _ => zero
  let massB := fun i : ℕ => if i < 10 then (1 : ℚ) else 0
  have hb : expf ∘ rowB = massB := by
    funext i
    simp only [Function.comp_apply, rowB, massB, apply_ite expf, zero, tail]
  rw [ha, hb]
  have totalA : routerSum (fun _ => 1) = 512 := by decide +kernel
  have totalB : routerSum massB = 10 := by decide +kernel
  simp only [routerTrace, totalA, totalB, show (0 : ℚ) < 512 by decide,
    show (0 : ℚ) < 10 by decide, ite_true]
  rw [ranked_antitone _ (fun _ _ _ => le_rfl)]
  have monoB : Antitone (fun i => roundBinary32 (massB i * roundBinary32 (1 / 10))) := by
    intro i j hij
    dsimp only [massB]
    split <;> split <;> first | rfl | decide +kernel | omega
  rw [ranked_antitone _ monoB]
  decide +kernel

/-- Track 9 uses a rounded division by the serial sum for every probability. -/
def leftFoldProbs (xs : List ℚ) : List ℚ :=
  let total := roundedSum xs
  xs.map fun x => roundBinary32 (x / total)

/-- The same three score levels in ID order, represented by their multiplicities. -/
def track9Row (first middle tail : ℚ) : List ℚ :=
  first :: (List.replicate 9 middle ++ List.replicate 502 tail)

private theorem exp_neg_nat_bounds (n : ℕ) (hn : n ≠ 0) :
    1 / (2.7182818286 : ℝ) ^ n < Real.exp (-(n : ℝ)) ∧
    Real.exp (-(n : ℝ)) < 1 / (2.7182818283 : ℝ) ^ n := by
  have conv : Real.exp (n : ℝ) = Real.exp 1 ^ n := by simp
  rw [Real.exp_neg, conv, ← one_div]
  exact ⟨one_div_lt_one_div_of_lt (by positivity)
    (pow_lt_pow_left₀ Real.exp_one_lt_d9 (Real.exp_pos _).le hn),
    one_div_lt_one_div_of_lt (by positivity)
    (pow_lt_pow_left₀ Real.exp_one_gt_d9 (by norm_num) hn)⟩

/-- Indexed form of the three constant runs in the Track 9 fixture. -/
def track9Score (first middle tail : ℚ) (i : ℕ) : ℚ :=
  if i = 0 then first else if i < 10 then middle else tail

private theorem track9_antitone (a b c : ℚ) (hab : b ≤ a) (hbc : c ≤ b) :
    Antitone (track9Score a b c) := by
  intro i j hij
  unfold track9Score
  split_ifs <;> first | assumption | rfl | exact hbc.trans hab | omega

private theorem track9_total :
    roundedSum (track9Row 1 (finiteValue 0x3a6f0b5d) (finiteValue 0x39afe108)) =
      9870077 / 8388608 := by
  let tail := finiteValue 0x39afe108
  let add := fun a x : ℚ => roundBinary32 (a + x)
  let firstBlock := 1 :: (List.replicate 9 (finiteValue 0x3a6f0b5d) ++ List.replicate 22 tail)
  -- After the first 32 entries, each block of 32 tails adds 90048 units of 2⁻²³.
  let acc := fun n : ℕ => (8519357 + 90048 * (n : ℚ)) / 8388608
  have block : ∀ i : Fin 15, (List.replicate 32 tail).foldl add (acc i) = acc (i.val + 1) := by
    decide +kernel
  have blocks (n : ℕ) (hn : n ≤ 15) :
      (List.replicate (32 * n) tail).foldl add (acc 0) = acc n := by
    induction n with
    | zero => rfl
    | succ n ih =>
      rw [Nat.mul_succ, List.replicate_add, List.foldl_append, ih (by omega)]
      exact block ⟨n, by omega⟩
  have start : firstBlock.foldl add 0 = acc 0 := by decide +kernel
  unfold roundedSum track9Row
  rw [show 502 = 22 + 32 * 15 by decide, List.replicate_add 22, ← List.append_assoc,
    ← List.cons_append, List.foldl_append, start, blocks 15 (by decide)]
  decide +kernel

/-- Rounding the shifted exponentials and replaying both left-fold schedules gives
winner words thirteen binary32 steps apart. The top ten agree on both paths. -/
theorem track9_left_fold_13ulp_witness :
    let e7 := finiteValue 0x3a6f0b5d
    let e8 := finiteValue 0x39afe108
    let masses := track9Row 1 e7 e8
    let total := roundedSum masses
    let prob := fun i => roundBinary32 (track9Score 1 e7 e8 i / total)
    let ids := List.range 512
    let legacy := rankedIDs 10 ids prob
    let direct := rankedIDs 10 ids (track9Score 0 (-7) (-8))
    let fullWeights := leftFoldProbs (legacy.map prob)
    let directWeights := leftFoldProbs (direct.map (track9Score 1 e7 e8))
    QSAExactDeadWorkAndSchedule.roundF32 (-11) (Real.exp (-7)) = (e7 : ℝ) ∧
    QSAExactDeadWorkAndSchedule.roundF32 (-12) (Real.exp (-8)) = (e8 : ℝ) ∧
    legacy = List.range 10 ∧ direct = List.range 10 ∧
    packFinite fullWeights[0]! = 0x3f7dea82 ∧ packFinite directWeights[0]! = 0x3f7dea8f ∧
    0x3f7dea8f - 0x3f7dea82 = (13 : ℕ) := by
  dsimp only
  have cell (n : ℕ) (hn : n ≠ 0) (e k : ℤ) (word : ℕ)
      (value : finiteValue word = (k : ℚ) * QSAExactDeadWorkAndSchedule.f32Quantum ℚ e)
      (lo : (k : ℝ) * QSAExactDeadWorkAndSchedule.f32Quantum ℝ e -
        QSAExactDeadWorkAndSchedule.f32Quantum ℝ e / 2 ≤ 1 / (2.7182818286 : ℝ) ^ n)
      (hi : 1 / (2.7182818283 : ℝ) ^ n ≤ (k : ℝ) * QSAExactDeadWorkAndSchedule.f32Quantum ℝ e +
        QSAExactDeadWorkAndSchedule.f32Quantum ℝ e / 2) :
      QSAExactDeadWorkAndSchedule.roundF32 e (Real.exp (-(n : ℝ))) = (finiteValue word : ℝ) := by
    rw [value]
    push_cast [QSAExactDeadWorkAndSchedule.f32Quantum]
    apply QSAExactDeadWorkAndSchedule.roundF32_of_interior
    obtain ⟨lower, upper⟩ := exp_neg_nat_bounds n hn
    rw [abs_lt]
    constructor <;> linarith
  refine ⟨cell 7 (by decide) (-11) (2 ^ 23 + 0x6f0b5d) _ (by decide +kernel)
      (by norm_num [QSAExactDeadWorkAndSchedule.f32Quantum])
      (by norm_num [QSAExactDeadWorkAndSchedule.f32Quantum]),
    cell 8 (by decide) (-12) (2 ^ 23 + 0x2fe108) _ (by decide +kernel)
      (by norm_num [QSAExactDeadWorkAndSchedule.f32Quantum])
      (by norm_num [QSAExactDeadWorkAndSchedule.f32Quantum]), ?_⟩
  let total := roundedSum (track9Row 1 (finiteValue 0x3a6f0b5d) (finiteValue 0x39afe108))
  have ht : total = 9870077 / 8388608 := track9_total
  have table : (fun i => roundBinary32 (track9Score 1 (finiteValue 0x3a6f0b5d)
      (finiteValue 0x39afe108) i / total)) =
      track9Score (roundBinary32 (1 / total)) (roundBinary32 (finiteValue 0x3a6f0b5d / total))
        (roundBinary32 (finiteValue 0x39afe108 / total)) := by
    funext i
    unfold track9Score
    split_ifs <;> rfl
  rw [table, ht, ranked_antitone _ (track9_antitone _ _ _ (by decide +kernel) (by decide +kernel)),
    ranked_antitone _ (track9_antitone _ _ _ (by decide) (by decide))]
  decide +kernel

/-- Dense greedy selection on three zero logits with lower-ID ties. -/
noncomputable def threeWinner (g₀ g₁ g₂ : ℝ) : ℕ :=
  if max g₁ g₂ ≤ g₀ then 0 else if g₂ ≤ g₁ then 1 else 2

/-- Pruning against the replacement maximum keeps the incumbent when it passes. -/
noncomputable def freshDecision (g₀ g₁ g₂ fresh : ℝ) : ℕ :=
  if fresh < g₀ then 0 else threeWinner g₀ g₁ g₂

open MeasureTheory

/-- Redrawing a tile maximum can prune the frozen winner on an open neighborhood.
For independent copies of its law with no atom at the cutoff, the strict crossing
event has probability exactly the product of the two tail probabilities. -/
theorem fresh_tile_gumbel_false_prune (μ : Measure ℝ) [IsProbabilityMeasure μ]
    (c : ℝ) (noTie : μ {c} = 0) :
    threeWinner 0 2 (-1) = 1 ∧ freshDecision 0 2 (-1) (-1) = 0 ∧
    (∀ a b d f : ℝ, |a| < 1/4 → |b - 2| < 1/4 → |d + 1| < 1/4 → |f + 1| < 1/4 →
      threeWinner a b d = 1 ∧ freshDecision a b d f = 0) ∧
    let q := μ.real (Set.Iio c)
    let cross := (μ.prod μ).real {p : ℝ × ℝ | p.1 < c ∧ c < p.2}
    cross = q * (1 - q) ∧ (0 < q → q < 1 → 0 < cross) := by
  refine ⟨by norm_num [threeWinner], by norm_num [freshDecision], ?_, ?_⟩
  · intro a b d f ha hb hd hf
    rw [abs_lt] at ha hb hd hf
    have low : f < a := by linarith
    have win : a < b := by linarith
    have second : d ≤ b := by linarith
    simp [threeWinner, freshDecision, second, low, win.not_ge]
  · have same : μ (Set.Iic c) = μ (Set.Iio c) := by
      rw [← Set.Iio_union_right, measure_union' (by simp [Set.disjoint_singleton_right])
        measurableSet_Iio, noTie, add_zero]
    have upper : μ.real (Set.Ioi c) = 1 - μ.real (Set.Iio c) := by
      rw [measureReal_def, ← Set.compl_Iic, prob_compl_eq_one_sub measurableSet_Iic, same,
        ENNReal.toReal_sub_of_le prob_le_one ENNReal.one_ne_top, ENNReal.toReal_one, measureReal_def]
    have cross : (μ.prod μ).real {p : ℝ × ℝ | p.1 < c ∧ c < p.2} =
        μ.real (Set.Iio c) * (1 - μ.real (Set.Iio c)) := by
      change (μ.prod μ).real (Set.Iio c ×ˢ Set.Ioi c) = _
      rw [measureReal_prod_prod, upper]
    exact ⟨cross, fun h₀ h₁ => cross.symm ▸ mul_pos h₀ (sub_pos.mpr h₁)⟩

end MLResearch.CarryCoalescingAndCertifiedHead
