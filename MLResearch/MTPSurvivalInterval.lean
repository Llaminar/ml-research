/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import Mathlib.Data.Finset.Max
import Mathlib.Data.List.Basic
import Mathlib.Tactic

/-!
# Exact survival score intervals

A population is a list of coupled prefix lengths, one per exposure. Counts summarize
observations at one depth. Clipping the same population at a candidate depth gives
the attainable scores. Subtree pruning uses per-exposure sets of reachable endpoints.
-/

namespace MLResearch.MTPSurvivalInterval

/-- Depth, runs, accepted total, zero runs, and full runs of one observed window. -/
structure Evidence where
  /-- Depth at which accepted prefix lengths are clipped. -/
  d : ℕ
  /-- Number of runs in the observed window. -/
  R : ℕ
  /-- Sum of the observed accepted prefix lengths. -/
  A : ℕ
  /-- Number of runs with accepted prefix length zero. -/
  Z : ℕ
  /-- Number of runs with accepted prefix length equal to `d`. -/
  F : ℕ
  deriving DecidableEq

/-- The observations have precisely the five recorded statistics. -/
def Summarizes (e : Evidence) (xs : List ℕ) : Prop :=
  xs.length = e.R ∧ (∀ x ∈ xs, x ≤ e.d) ∧ xs.sum = e.A ∧
    xs.count 0 = e.Z ∧ xs.count e.d = e.F

/-- Publication evidence supplied by the commit owner for each run in the same window. -/
def SupportedWindow (e : Evidence) (eligible : ℕ → Prop) (accepted verified : List ℕ) : Prop :=
  Summarizes e accepted ∧ (List.range e.R).Forall eligible ∧
    verified = accepted.map (1 + ·)

/-- Number of interior observations. -/
def Evidence.n (e : Evidence) : ℕ := e.R - e.Z - e.F

/-- Sum of the interior observations. -/
def Evidence.S (e : Evidence) : ℕ := e.A - e.d * e.F

/-- Production count checks following the separate depth and nonempty-window guards. -/
def ValidCounts (e : Evidence) : Prop :=
  e.Z ≤ e.R ∧ e.F ≤ e.R - e.Z ∧ e.A ≤ e.d * e.R ∧ e.d * e.F ≤ e.A ∧
    if e.d = 1 then e.n = 0 ∧ e.A = e.F
    else e.n ≤ e.S ∧ e.S ≤ (e.d - 1) * e.n

/-- The clipped excess of a population packed into bins of capacity `c`. -/
def packedClip (c a s : ℕ) : ℕ := s / c * a + min (s % c) a

/-- Production integer endpoints for accepted prefixes. -/
def acceptedInterval (e : Evidence) (k : ℕ) : ℕ × ℕ :=
  if e.d < k then (e.A, e.A + (k - e.d) * e.F)
  else if k < e.d then
    if e.d = 2 then (e.F + e.n, e.F + e.n)
    else (k * e.F + e.n + packedClip (e.d - 2) (k - 1) (e.S - e.n),
      k * e.F + min e.S (k * e.n))
  else (e.A, e.A)

/-- Verified-state progress adds one per eligible transaction. -/
def progressInterval (e : Evidence) (k : ℕ) : ℕ × ℕ :=
  (e.R + (acceptedInterval e k).1, e.R + (acceptedInterval e k).2)

/-- Candidate observations and incumbent observations come from identical latent runs. -/
def Compatible (e : Evidence) (k : ℕ) (zs : List ℕ) : Prop :=
  ∃ xs : List ℕ, Summarizes e (xs.map (min e.d)) ∧ zs = xs.map (min k)

/-- Latent depths can be capped at the larger of the two depths without changing either view. -/
theorem compatible_iff_bounded (e : Evidence) (k : ℕ) (zs : List ℕ) :
    Compatible e k zs ↔ ∃ xs : List ℕ, (∀ x ∈ xs, x ≤ max e.d k) ∧
      Summarizes e (xs.map (min e.d)) ∧ zs = xs.map (min k) := by
  constructor
  · rintro ⟨xs, h, rfl⟩
    refine ⟨xs.map (min (max e.d k)), ?_, ?_, ?_⟩
    · intro x hx
      obtain ⟨y, _, rfl⟩ := List.mem_map.mp hx
      exact min_le_left _ _
    · simpa [List.map_map, Function.comp_def, ← min_assoc] using h
    · simp [List.map_map, Function.comp_def, ← min_assoc]
  · rintro ⟨xs, _, h, he⟩
    exact ⟨xs, h, he⟩

/-- A realizable accepted total at the candidate depth. -/
def Attainable (e : Evidence) (k v : ℕ) : Prop :=
  ∃ zs, Compatible e k zs ∧ zs.sum = v

/-- A realizable progress total at the candidate depth. -/
def ProgressAttainable (e : Evidence) (k p : ℕ) : Prop :=
  ∃ v, Attainable e k v ∧ p = e.R + v

/-- Membership and attainment of both bounds of an interval. -/
def Exact (P : ℕ → Prop) (l u : ℕ) : Prop :=
  IsLeast {v | P v} l ∧ IsGreatest {v | P v} u

private theorem sum_bounds {l u : ℕ} {xs : List ℕ}
    (h : ∀ x ∈ xs, l ≤ x ∧ x ≤ u) :
    l * xs.length ≤ xs.sum ∧ xs.sum ≤ u * xs.length := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    obtain ⟨hl, hu⟩ := h x (by simp)
    obtain ⟨il, iu⟩ := ih (fun y hy => h y (by simp [hy]))
    simp only [List.length_cons, Nat.mul_add, Nat.mul_one, List.sum_cons]
    omega

/-- Construct exactly `n` bounded loads with any specified sum up to capacity. -/
theorem bounded_fill (n c s : ℕ) (hs : s ≤ n * c) :
    ∃ xs : List ℕ, xs.length = n ∧ (∀ x ∈ xs, x ≤ c) ∧ xs.sum = s := by
  induction n generalizing s with
  | zero => exact ⟨[], rfl, by simp, by simpa [eq_comm] using hs⟩
  | succ n ih =>
    rw [Nat.succ_mul] at hs
    obtain ⟨xs, hn, hx, ht⟩ := ih (s - min s c) (by omega)
    refine ⟨min s c :: xs, by simp [hn], ?_, by simp [ht]⟩
    intro y hy
    rcases List.mem_cons.mp hy with rfl | hy
    · exact min_le_right _ _
    · exact hx y hy

private theorem sum_offset (l : ℕ) (xs : List ℕ) :
    (xs.map (l + ·)).sum = l * xs.length + xs.sum := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp [ih, Nat.mul_add]; omega

/-- Fill a closed integer interval with prescribed cardinality and sum. -/
theorem bounded_fill_interval (n l u s : ℕ) (hlu : l ≤ u)
    (hl : l * n ≤ s) (hu : s ≤ u * n) :
    ∃ xs : List ℕ, xs.length = n ∧ (∀ x ∈ xs, l ≤ x ∧ x ≤ u) ∧ xs.sum = s := by
  obtain ⟨ys, hn, hy, ht⟩ := bounded_fill n (u - l) (s - l * n) (by
    rw [Nat.mul_comm n, Nat.sub_mul]; omega)
  refine ⟨ys.map (l + ·), by simp [hn], ?_, by rw [sum_offset, hn, ht]; omega⟩
  intro x hx
  obtain ⟨y, hym, rfl⟩ := List.mem_map.mp hx
  specialize hy y hym
  omega

private def inside (d : ℕ) (xs : List ℕ) := xs.filter (fun x => 0 < x ∧ x < d)

private theorem inside_bounds {d x : ℕ} {xs : List ℕ} (hx : x ∈ inside d xs) :
    0 < x ∧ x < d := by simpa [inside] using (List.mem_filter.mp hx).2

private theorem partition_sum (f : ℕ → ℕ) {d : ℕ} (hd : 0 < d) (xs : List ℕ)
    (hb : ∀ x ∈ xs, x ≤ d) :
    (xs.map f).sum = f 0 * xs.count 0 + f d * xs.count d + ((inside d xs).map f).sum := by
  induction xs with
  | nil => simp [inside]
  | cons x xs ih =>
    have hx := hb x (by simp)
    specialize ih (fun y hy => hb y (by simp [hy]))
    by_cases hz : x = 0
    · subst x
      simp [inside, hd.ne, ih, Nat.mul_add, Nat.add_assoc,
        Nat.add_comm, Nat.add_left_comm]
    · by_cases hf : x = d
      · subst x
        simp [inside, hz, ih, Nat.mul_add, Nat.add_assoc, Nat.add_comm]
      · have hi : 0 < x ∧ x < d := by omega
        simp [inside, hi, hz, hf, ih, Nat.add_assoc,
          Nat.add_comm, Nat.add_left_comm]

private theorem parts {e : Evidence} {xs : List ℕ} (hd : 0 < e.d) (h : Summarizes e xs) :
    xs.length = e.Z + e.F + (inside e.d xs).length ∧
    xs.sum = e.d * e.F + (inside e.d xs).sum := by
  obtain ⟨_, hb, _, hz, hf⟩ := h
  constructor
  · simpa [hz, hf, List.map_const', List.sum_replicate] using
      partition_sum (fun _ => 1) hd xs hb
  · simpa [hz, hf] using partition_sum id hd xs hb

private def population (z f d : ℕ) (xs : List ℕ) :=
  List.replicate z 0 ++ List.replicate f d ++ xs

private theorem population_sum (g : ℕ → ℕ) (z f d : ℕ) (xs : List ℕ) :
    ((population z f d xs).map g).sum = g 0 * z + g d * f + (xs.map g).sum := by
  simp [population, List.sum_replicate, Nat.mul_comm, Nat.add_assoc]

private theorem population_summary {e : Evidence} (hd : 0 < e.d) {xs : List ℕ}
    (hn : e.R = e.Z + e.F + xs.length) (hs : e.A = e.d * e.F + xs.sum)
    (hi : ∀ x ∈ xs, 0 < x ∧ x < e.d) :
    Summarizes e (population e.Z e.F e.d xs) := by
  have hz : 0 ∉ xs := fun h => (hi 0 h).1.false
  have hf : e.d ∉ xs := fun h => (hi e.d h).2.false
  refine ⟨by simp [population, hn, Nat.add_assoc], ?_, ?_, ?_, ?_⟩
  · intro x hx
    simp only [population, List.mem_append, List.mem_replicate] at hx
    rcases hx with ((⟨_, rfl⟩ | ⟨_, rfl⟩) | hx)
    · exact Nat.zero_le _
    · exact le_rfl
    · exact (hi x hx).2.le
  · simpa [hs] using population_sum id e.Z e.F e.d xs
  · simp [population, List.count_replicate, hd.ne', List.count_eq_zero.mpr hz]
  · simp [population, List.count_replicate, hd.ne, List.count_eq_zero.mpr hf]

private theorem interior_exists {e : Evidence} (hd : 0 < e.d) (hv : ValidCounts e) :
    ∃ xs : List ℕ, xs.length = e.n ∧ (∀ x ∈ xs, 0 < x ∧ x < e.d) ∧ xs.sum = e.S := by
  obtain ⟨_, _, _, _, h⟩ := hv
  split at h
  next h1 =>
    refine ⟨[], by simp [h.1], by simp, ?_⟩
    simp [Evidence.S, h1, h.2]
  next h1 =>
    obtain ⟨xs, hn, hi, hs⟩ := bounded_fill_interval e.n 1 (e.d - 1) e.S
      (by omega) (by simpa using h.1) h.2
    exact ⟨xs, hn, fun x hx => by have := hi x hx; omega, hs⟩

private theorem realize {e : Evidence} (hd : 0 < e.d) (hv : ValidCounts e) {xs : List ℕ}
    (hn : xs.length = e.n) (hi : ∀ x ∈ xs, 0 < x ∧ x < e.d) (hs : xs.sum = e.S) :
    Summarizes e (population e.Z e.F e.d xs) := by
  obtain ⟨hz, hf, _, ha, _⟩ := hv
  apply population_summary hd _ _ hi
  · rw [hn, Evidence.n]; omega
  · rw [hs, Evidence.S]; omega

/-- The count guard is necessary and sufficient at every positive depth, even for zero runs. -/
theorem counts_iff_realizable (e : Evidence) (hd : 0 < e.d) :
    ValidCounts e ↔ ∃ xs, Summarizes e xs := by
  constructor
  · intro hv
    obtain ⟨xs, hn, hi, hs⟩ := interior_exists hd hv
    exact ⟨_, realize hd hv hn hi hs⟩
  · rintro ⟨xs, h⟩
    obtain ⟨hl, hs⟩ := parts hd h
    rw [h.1] at hl
    rw [h.2.2.1] at hs
    have hb := (sum_bounds (l := 0) (fun x hx => ⟨Nat.zero_le x, h.2.1 x hx⟩)).2
    rw [h.1, h.2.2.1] at hb
    have hn : e.n = (inside e.d xs).length := by unfold Evidence.n; omega
    have ht : e.S = (inside e.d xs).sum := by unfold Evidence.S; omega
    have ⟨il, iu⟩ := sum_bounds (xs := inside e.d xs) (l := 1) (u := e.d - 1)
      (fun x hx => by have := inside_bounds hx; omega)
    refine ⟨by omega, by omega, hb, by omega, ?_⟩
    rw [hn, ht]
    split
    next he =>
      simp only [he, Nat.sub_self, Nat.zero_mul, Nat.one_mul] at *
      omega
    next => simpa using And.intro il iu

/-- Residues can be merged without increasing their clipped load, including a carry. -/
theorem clipped_pair (a c x y : ℕ) (ha : a ≤ c) (hx : x ≤ c) (hy : y ≤ c) :
    min (x + y) a ≤ min x a + min y a ∧
      (c ≤ x + y → a + min (x + y - c) a ≤ min x a + min y a) := by
  omega

private theorem packed_add_mul (c a r q : ℕ) (hc : 0 < c) :
    packedClip c a (r + q * c) = packedClip c a r + q * a := by
  simp [packedClip, Nat.add_mul_div_right _ _ hc, Nat.add_mul, Nat.add_right_comm]

private theorem packed_small {c a t : ℕ} (hc : 0 < c) (ha : a ≤ c) (ht : t ≤ c) :
    packedClip c a t = min t a := by
  rcases ht.eq_or_lt with rfl | h
  · simp [packedClip, Nat.div_self hc, ha]
  · simp [packedClip, Nat.div_eq_of_lt h, Nat.mod_eq_of_lt h]

/-- The production quotient/remainder expression is subadditive across arbitrary loads. -/
theorem packedClip_subadd {c a : ℕ} (hc : 0 < c) (ha : a ≤ c) (x y : ℕ) :
    packedClip c a (x + y) ≤ packedClip c a x + packedClip c a y := by
  let r := x % c
  let t := y % c
  have hr : r < c := Nat.mod_lt _ hc
  have ht : t < c := Nat.mod_lt _ hc
  have hxy : x + y = (r + t) + (x / c + y / c) * c := by
    dsimp [r, t]
    rw [Nat.add_mul]
    have := Nat.mod_add_div' x c
    have := Nat.mod_add_div' y c
    omega
  have hp := clipped_pair a c r t ha hr.le ht.le
  have hm : packedClip c a (r + t) ≤ min r a + min t a := by
    by_cases h : r + t ≤ c
    · rw [packed_small hc ha h]; exact hp.1
    · have he : r + t = (r + t - c) + 1 * c := by omega
      rw [he, packed_add_mul _ _ _ _ hc, packed_small hc ha (by omega), one_mul]
      have := hp.2 (by omega)
      omega
  rw [hxy, packed_add_mul _ _ _ _ hc, Nat.add_mul]
  change _ ≤ x / c * a + min r a + (y / c * a + min t a)
  omega

/-- Packing the total excess gives a lower bound for every list of bounded loads. -/
theorem clipped_loads_lower {c a : ℕ} (hc : 0 < c) (ha : a ≤ c) (xs : List ℕ)
    (hb : ∀ x ∈ xs, x ≤ c) :
    packedClip c a xs.sum ≤ (xs.map (min a)).sum := by
  induction xs with
  | nil => simp [packedClip]
  | cons x xs ih =>
    have hp := packedClip_subadd hc ha x xs.sum
    rw [packed_small hc ha (hb x (by simp)), min_comm x] at hp
    specialize ih (fun y hy => hb y (by simp [hy]))
    simp only [List.sum_cons, List.map_cons]
    omega

/-- Filling bins to capacity before opening the next one attains the packed bound. -/
theorem packed_lower_witness (c a n s : ℕ) (hc : 0 < c) (ha : a ≤ c) (hs : s ≤ c * n) :
    ∃ xs : List ℕ, xs.length = n ∧ (∀ x ∈ xs, x ≤ c) ∧ xs.sum = s ∧
      (xs.map (min a)).sum = packedClip c a s := by
  induction n generalizing s with
  | zero =>
    have he : s = 0 := by simpa using hs
    subst s
    exact ⟨[], by simp [packedClip]⟩
  | succ n ih =>
    rw [Nat.mul_succ] at hs
    by_cases h : s ≤ c
    · refine ⟨s :: List.replicate n 0, by simp, ?_, by simp, ?_⟩
      · intro x hx
        simp only [List.mem_cons, List.mem_replicate] at hx
        rcases hx with rfl | ⟨_, rfl⟩
        · exact h
        · omega
      · simp [packed_small hc ha h, min_comm]
    · obtain ⟨ys, hn, hy, ht, hp⟩ := ih (s - c) (by omega)
      refine ⟨c :: ys, by simp [hn], ?_, by simp [ht]; omega, ?_⟩
      · intro x hx
        rcases List.mem_cons.mp hx with rfl | hx
        · exact le_rfl
        · exact hy x hx
      · have he : s = (s - c) + 1 * c := by omega
        calc
          _ = a + packedClip c a (s - c) := by simp [ha, hp]
          _ = packedClip c a ((s - c) + 1 * c) := by
            rw [packed_add_mul _ _ _ _ hc, one_mul, Nat.add_comm]
          _ = _ := congrArg _ he.symm

private theorem clip_id {xs : List ℕ} {k : ℕ} (h : ∀ x ∈ xs, x ≤ k) :
    xs.map (min k) = xs := by
  conv_rhs => rw [← List.map_id xs]
  apply List.map_congr_left
  exact fun x hx => min_eq_right (h x hx)

private theorem truncation_iff {e : Evidence} {k v : ℕ} (hk : k ≤ e.d) :
    Attainable e k v ↔ ∃ xs, Summarizes e xs ∧ (xs.map (min k)).sum = v := by
  constructor
  · rintro ⟨_, ⟨xs, h, rfl⟩, rfl⟩
    refine ⟨_, h, ?_⟩
    simp [List.map_map, Function.comp_def, ← min_assoc, hk]
  · rintro ⟨xs, h, rfl⟩
    exact ⟨_, ⟨xs, by rwa [clip_id h.2.1], rfl⟩, rfl⟩

private theorem truncation_parts {e : Evidence} {k v : ℕ} (hd : 0 < e.d)
    (hv : ValidCounts e) (hk : k ≤ e.d) :
    Attainable e k v ↔ ∃ xs : List ℕ, xs.length = e.n ∧
      (∀ x ∈ xs, 0 < x ∧ x < e.d) ∧ xs.sum = e.S ∧
      k * e.F + (xs.map (min k)).sum = v := by
  rw [truncation_iff hk]
  constructor
  · rintro ⟨ys, h, rfl⟩
    obtain ⟨hl, hs⟩ := parts hd h
    rw [h.1] at hl
    rw [h.2.2.1] at hs
    refine ⟨inside e.d ys, by unfold Evidence.n; omega, fun _ => inside_bounds,
      by unfold Evidence.S; omega, ?_⟩
    simpa [hk, h.2.2.2.2] using (partition_sum (min k) hd ys h.2.1).symm
  · rintro ⟨xs, hn, hi, hs, rfl⟩
    exact ⟨_, realize hd hv hn hi hs, by simpa [hk] using population_sum (min k) e.Z e.F e.d xs⟩

private theorem clipped_le (xs : List ℕ) (k : ℕ) :
    (xs.map (min k)).sum ≤ xs.sum ∧ (xs.map (min k)).sum ≤ k * xs.length := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.mul_succ]
    omega

/-- The upper truncation formula bounds every population and is attained by filling
interiors entirely below or entirely above the candidate depth. -/
theorem clipped_sum_upper {e : Evidence} (hv : ValidCounts e) {k : ℕ}
    (hk : 0 < k) (hlt : k < e.d) :
    IsGreatest {v | Attainable e k v} (k * e.F + min e.S (k * e.n)) := by
  have hd : 0 < e.d := by omega
  have hi := hv.2.2.2.2
  simp only [show e.d ≠ 1 by omega, ↓reduceIte] at hi
  constructor
  · apply (truncation_parts hd hv hlt.le).2
    by_cases h : e.S ≤ k * e.n
    · obtain ⟨xs, hn, hb, hs⟩ := bounded_fill_interval e.n 1 k e.S hk (by simpa using hi.1) h
      exact ⟨xs, hn, fun x hx => ⟨(hb x hx).1, (hb x hx).2.trans_lt hlt⟩, hs,
        by rw [clip_id (fun x hx => (hb x hx).2), hs, min_eq_left h]⟩
    · obtain ⟨xs, hn, hb, hs⟩ := bounded_fill_interval e.n k (e.d - 1) e.S
        (by omega) (by omega) hi.2
      have he : xs.map (min k) = xs.map (fun _ => k) :=
        List.map_congr_left fun x hx => min_eq_left (hb x hx).1
      refine ⟨xs, hn, fun x hx => by have := hb x hx; omega, hs, ?_⟩
      simp [he, List.map_const', hn, min_eq_right (by omega : k * e.n ≤ e.S), Nat.mul_comm]
  · intro v hvv
    obtain ⟨xs, hn, _, hs, rfl⟩ := (truncation_parts hd hv hlt.le).1 hvv
    have hu := clipped_le xs k
    rw [hn, hs] at hu
    omega

private theorem clip_offset (k : ℕ) (hk : 0 < k) (xs : List ℕ) :
    ((xs.map (1 + ·)).map (min k)).sum = xs.length + (xs.map (min (k - 1))).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp only [List.map_cons, List.sum_cons, List.length_cons, ih]; omega

private theorem clipped_sum_lower {e : Evidence} (hv : ValidCounts e) {k : ℕ}
    (hk : 0 < k) (hlt : k < e.d) (hd : 2 < e.d) :
    IsLeast {v | Attainable e k v}
      (k * e.F + e.n + packedClip (e.d - 2) (k - 1) (e.S - e.n)) := by
  have hc : 0 < e.d - 2 := by omega
  have ha : k - 1 ≤ e.d - 2 := by omega
  have hi := hv.2.2.2.2
  simp only [show e.d ≠ 1 by omega, ↓reduceIte] at hi
  have hj : (e.d - 1) * e.n = (e.d - 2) * e.n + e.n := by
    conv_lhs => rw [show e.d - 1 = (e.d - 2) + 1 by omega, Nat.add_mul, one_mul]
  constructor
  · obtain ⟨ys, hn, hb, hs, hp⟩ := packed_lower_witness (e.d - 2) (k - 1) e.n
      (e.S - e.n) hc ha (by omega)
    apply (truncation_parts (by omega) hv hlt.le).2
    refine ⟨ys.map (1 + ·), by simp [hn], ?_, by rw [sum_offset, hn, hs, one_mul]; omega, ?_⟩
    · intro x hx
      obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx
      specialize hb y hy
      omega
    · rw [clip_offset k hk, hn, hp, Nat.add_assoc]
  · intro v hh
    obtain ⟨xs, hn, hb, hs, rfl⟩ := (truncation_parts (by omega) hv hlt.le).1 hh
    let ys := xs.map (· - 1)
    have hys : ys.map (1 + ·) = xs := by
      rw [List.map_map]
      conv_rhs => rw [← List.map_id xs]
      exact List.map_congr_left fun x hx => by have := hb x hx; dsimp; omega
    have hlen : ys.length = e.n := by simpa [ys] using hn
    have hsum := sum_offset 1 ys
    rw [hys, hs, hlen, one_mul] at hsum
    have hlow := clipped_loads_lower hc ha ys (by
      intro t ht
      obtain ⟨x, hx, rfl⟩ := List.mem_map.mp ht
      have := hb x hx
      omega)
    rw [← hys, clip_offset k hk, hlen]
    rw [show e.S - e.n = ys.sum by omega]
    omega

private theorem extension_bounds (d k : ℕ) (hk : d ≤ k) (xs : List ℕ) :
    (xs.map (min d)).sum ≤ (xs.map (min k)).sum ∧
    (xs.map (min k)).sum ≤ (xs.map (min d)).sum + (k - d) * (xs.map (min d)).count d := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    by_cases hx : d ≤ x
    · simp only [List.map_cons, List.sum_cons, min_eq_left hx, List.count_cons_self, Nat.mul_succ]
      omega
    · have he : x < d := by omega
      simp [min_eq_right he.le, min_eq_right (he.le.trans hk), he.ne, ih.1, ih.2,
        Nat.add_assoc]

private theorem extension_witness {d k : ℕ} (hk : d ≤ k) (xs : List ℕ)
    (hb : ∀ x ∈ xs, x ≤ d) :
    ∃ ys : List ℕ, ys.map (min d) = xs ∧
      (ys.map (min k)).sum = xs.sum + (k - d) * xs.count d := by
  induction xs with
  | nil => exact ⟨[], by simp⟩
  | cons x xs ih =>
    have hx := hb x (by simp)
    obtain ⟨ys, hy, hs⟩ := ih (fun y hh => hb y (by simp [hh]))
    by_cases he : x = d
    · subst x
      exact ⟨k :: ys, by simp [hk, hy], by simp [hs, Nat.mul_succ]; omega⟩
    · exact ⟨x :: ys, by simp [hx, hy], by simp [hx.trans hk, he, hs, Nat.add_assoc]⟩

/-- Extending the depth can extend precisely the full runs. Both bounds are realized,
also when incumbent and candidate depths coincide. -/
theorem extension_endpoints {e : Evidence} (hd : 0 < e.d) (hv : ValidCounts e) {k : ℕ}
    (hk : e.d ≤ k) : Exact (Attainable e k) e.A (e.A + (k - e.d) * e.F) := by
  obtain ⟨xs, h⟩ := (counts_iff_realizable e hd).1 hv
  have lo : Attainable e k e.A :=
    ⟨_, ⟨xs, by rwa [clip_id h.2.1], rfl⟩, by rw [clip_id (fun x hx => (h.2.1 x hx).trans hk)]; exact h.2.2.1⟩
  obtain ⟨ys, ho, ht⟩ := extension_witness hk xs h.2.1
  have hi : Attainable e k (e.A + (k - e.d) * e.F) :=
    ⟨_, ⟨ys, by rwa [ho], rfl⟩, by rwa [h.2.2.1, h.2.2.2.2] at ht⟩
  have hb (v : ℕ) (hh : Attainable e k v) : e.A ≤ v ∧ v ≤ e.A + (k - e.d) * e.F := by
    obtain ⟨_, ⟨ws, hw, rfl⟩, rfl⟩ := hh
    simpa [hw.2.2.1, hw.2.2.2.2] using extension_bounds e.d k hk ws
  exact ⟨⟨lo, fun v hh => (hb v hh).1⟩, ⟨hi, fun v hh => (hb v hh).2⟩⟩

/-- At equal depths the bounds both equal the observed accepted count. -/
theorem same_depth_endpoints {e : Evidence} (hd : 0 < e.d) (hv : ValidCounts e) :
    Exact (Attainable e e.d) e.A e.A := by simpa using extension_endpoints hd hv le_rfl

/-- Removing the last depth loses exactly one accepted token on each full observation. -/
theorem adjacent_endpoints {e : Evidence} (hd : 0 < e.d) (hv : ValidCounts e) :
    Exact (Attainable e (e.d - 1)) (e.A - e.F) (e.A - e.F) := by
  have he : (e.d - 1) * e.F + e.F = e.d * e.F := by
    rw [← Nat.succ_mul, show (e.d - 1).succ = e.d by omega]
  have eqv (v : ℕ) : Attainable e (e.d - 1) v ↔ v = e.A - e.F := by
    rw [truncation_parts hd hv (Nat.sub_le ..)]
    have ha := hv.2.2.2.1
    have hs : e.S = e.A - e.d * e.F := rfl
    constructor
    · rintro ⟨xs, _, hb, ht, rfl⟩
      rw [clip_id (fun x hx => by have := hb x hx; omega), ht]
      omega
    · rintro rfl
      obtain ⟨xs, hn, hb, ht⟩ := interior_exists hd hv
      refine ⟨xs, hn, hb, ht, ?_⟩
      rw [clip_id (fun x hx => by have := hb x hx; omega), ht]
      omega
  exact ⟨⟨(eqv _).2 rfl, fun v h => ((eqv v).1 h).ge⟩,
    ⟨(eqv _).2 rfl, fun v h => ((eqv v).1 h).le⟩⟩

/-- Both production accepted endpoints are attained, and bound every compatible population. -/
theorem acceptedInterval_exact {e : Evidence} (hd : 0 < e.d) (hv : ValidCounts e)
    {k : ℕ} (hk : 0 < k) :
    Exact (Attainable e k) (acceptedInterval e k).1 (acceptedInterval e k).2 := by
  unfold acceptedInterval
  split
  next h => exact extension_endpoints hd hv h.le
  next =>
    split
    next h =>
      split
      next h2 =>
        have hk1 : k = e.d - 1 := by omega
        have ht := hv.2.2.2.2
        have hf := hv.2.2.2.1
        simp [h2, Evidence.S] at ht hf
        have he : e.F + e.n = e.A - e.F := by omega
        rw [he, hk1]
        exact adjacent_endpoints hd hv
      next h2 => exact ⟨clipped_sum_lower hv hk h (by omega), clipped_sum_upper hv hk h⟩
    next =>
      have he : k = e.d := by omega
      subst k
      exact same_depth_endpoints hd hv

/-- The production progress interval is exactly the attained accepted interval plus the exposure. -/
theorem progressInterval_exact {e : Evidence} (hd : 0 < e.d) (hv : ValidCounts e)
    {k : ℕ} (hk : 0 < k) :
    Exact (ProgressAttainable e k) (progressInterval e k).1 (progressInterval e k).2 := by
  obtain ⟨⟨hl, lb⟩, ⟨hu, ub⟩⟩ := acceptedInterval_exact hd hv hk
  constructor
  · refine ⟨⟨_, hl, rfl⟩, ?_⟩
    rintro _ ⟨v, hh, rfl⟩
    exact Nat.add_le_add_left (lb hh) _
  · refine ⟨⟨_, hu, rfl⟩, ?_⟩
    rintro _ ⟨v, hh, rfl⟩
    exact Nat.add_le_add_left (ub hh) _

/-- Every compatible progress result fits in 36 bits under the production input widths. -/
theorem progress_overflow_bound {e : Evidence} {k p : ℕ} (hr : e.R ≤ 2^32 - 1)
    (hk : k ≤ 15) (hp : ProgressAttainable e k p) : p ≤ 16 * e.R ∧ 16 * e.R < 2^36 := by
  obtain ⟨_, ⟨_, ⟨xs, h, rfl⟩, rfl⟩, rfl⟩ := hp
  have hn := h.1
  simp only [List.length_map] at hn
  have hb := (clipped_le xs k).2.trans (Nat.mul_le_mul_right xs.length hk)
  rw [hn] at hb
  omega

/-- The incumbent and both reported progress endpoints satisfy the production width guard. -/
theorem interval_overflow_bound {e : Evidence} {k : ℕ} (hd : 0 < e.d) (hd' : e.d ≤ 15)
    (hv : ValidCounts e) (hk : 0 < k) (hk' : k ≤ 15) (hr : e.R ≤ 2^32 - 1) :
    e.R + e.A ≤ 16 * e.R ∧ (progressInterval e k).1 ≤ 16 * e.R ∧
      (progressInterval e k).2 ≤ 16 * e.R ∧ 16 * e.R < 2^36 := by
  have hx := progressInterval_exact hd hv hk
  have ho := progress_overflow_bound hr hk' hx.2.1
  have hi := hv.2.2.1.trans (Nat.mul_le_mul_right e.R hd')
  exact ⟨by omega, (progress_overflow_bound hr hk' hx.1.1).1, ho⟩

/-- Production classifications, including the result of a failed adapter guard. -/
inductive ScoreClass where
  | Invalid | Incumbent | Dominated | Supported | Unresolved
  deriving DecidableEq, Repr

/-- Adapter checks for costs, including consistency at equal depth. -/
def ValidCosts (e : Evidence) (k oldCost newCost : ℕ) : Prop :=
  0 < oldCost ∧ 0 < newCost ∧ (k = e.d → oldCost = newCost)

/-- A strict same-exposure score win, compared with exact integer cross-products. -/
def Wins (e : Evidence) (oldCost newCost p : ℕ) : Prop :=
  (e.R + e.A) * newCost < p * oldCost

/-- Classify by the same upper-tie and strict-lower comparisons as the production evaluator. -/
def scoreClass (e : Evidence) (k oldCost newCost : ℕ) : ScoreClass :=
  if k = e.d then .Incumbent
  else if (progressInterval e k).2 * oldCost ≤ (e.R + e.A) * newCost then .Dominated
  else if (e.R + e.A) * newCost < (progressInterval e k).1 * oldCost then .Supported
  else .Unresolved

private instance (e : Evidence) : Decidable (ValidCounts e) := by
  unfold ValidCounts
  infer_instance

private instance (e : Evidence) (k old new : ℕ) : Decidable (ValidCosts e k old new) := by
  unfold ValidCosts
  infer_instance

/-- The production adapter accepts the caller's evidence scope, checks the two depths,
nonempty exposure, count consistency, and costs, and reports invalid inputs. -/
def checkedScore (scopeSupported : Bool) (e : Evidence) (k old new : ℕ) : ScoreClass :=
  if scopeSupported && decide (1 ≤ e.d ∧ e.d ≤ 15 ∧ 0 < e.R ∧ ValidCounts e ∧
      1 ≤ k ∧ k ≤ 15 ∧ ValidCosts e k old new) then scoreClass e k old new
  else .Invalid

/-- An eligible window publishes the incumbent progress used in the score comparison. -/
theorem supported_progress {e : Evidence} {eligible : ℕ → Prop} {accepted verified : List ℕ}
    (h : SupportedWindow e eligible accepted verified) : verified.sum = e.R + e.A := by
  rw [h.2.2, sum_offset, h.1.1, h.1.2.2.1, one_mul]

/-- With positive exposure and costs, the integer test compares progress per unit of cost. -/
theorem wins_iff_rate {e : Evidence} {k oldCost newCost p : ℕ} (hr : 0 < e.R)
    (hc : ValidCosts e k oldCost newCost) :
    Wins e oldCost newCost p ↔
      ((e.R + e.A : ℕ) : ℚ) / (e.R * oldCost) < (p : ℚ) / (e.R * newCost) := by
  obtain ⟨ho, hn, _⟩ := hc
  rw [div_lt_div_iff₀ (by positivity) (by positivity)]
  unfold Wins
  rw [← Nat.cast_mul, ← Nat.cast_mul, ← Nat.cast_mul, ← Nat.cast_mul, Nat.cast_lt]
  simpa [Nat.mul_left_comm, Nat.mul_comm, Nat.mul_assoc] using
    (Nat.mul_lt_mul_left hr (b := (e.R + e.A) * newCost) (c := p * oldCost)).symm

/-- Incumbency is equal depth. At different depths the three classes characterize
no strict wins, universal strict wins, and the existence of both kinds of population. -/
theorem score_sound {e : Evidence} (hd : 0 < e.d) (hv : ValidCounts e) {k old new : ℕ}
    (hk : 0 < k) :
    (scoreClass e k old new = .Incumbent ↔ k = e.d) ∧
    (scoreClass e k old new = .Dominated ↔ k ≠ e.d ∧
      ∀ p, ProgressAttainable e k p → ¬ Wins e old new p) ∧
    (scoreClass e k old new = .Supported ↔ k ≠ e.d ∧
      ∀ p, ProgressAttainable e k p → Wins e old new p) ∧
    (scoreClass e k old new = .Unresolved ↔ k ≠ e.d ∧
      (∃ p, ProgressAttainable e k p ∧ ¬ Wins e old new p) ∧
      ∃ p, ProgressAttainable e k p ∧ Wins e old new p) := by
  obtain ⟨⟨lh, lb⟩, ⟨uh, ub⟩⟩ := progressInterval_exact hd hv hk
  have mono {x y : ℕ} (h : x ≤ y) (hw : Wins e old new x) : Wins e old new y :=
    hw.trans_le (Nat.mul_le_mul_right _ h)
  have hdom : (∀ p, ProgressAttainable e k p → ¬ Wins e old new p) ↔
      ¬ Wins e old new (progressInterval e k).2 :=
    ⟨fun h => h _ uh, fun h _ hp hw => h (mono (ub hp) hw)⟩
  have hsup : (∀ p, ProgressAttainable e k p → Wins e old new p) ↔
      Wins e old new (progressInterval e k).1 :=
    ⟨fun h => h _ lh, fun h _ hp => mono (lb hp) h⟩
  have he : (∃ p, ProgressAttainable e k p ∧ ¬ Wins e old new p) ↔
      ¬ Wins e old new (progressInterval e k).1 :=
    ⟨fun ⟨_, hp, hn⟩ hw => hn (mono (lb hp) hw), fun hn => ⟨_, lh, hn⟩⟩
  have hw : (∃ p, ProgressAttainable e k p ∧ Wins e old new p) ↔
      Wins e old new (progressInterval e k).2 :=
    ⟨fun ⟨_, hp, hw⟩ => mono (ub hp) hw, fun hw => ⟨_, uh, hw⟩⟩
  have hlu := @mono _ _ (lb uh)
  rw [hdom, hsup, he, hw]
  clear hdom hsup he hw mono lb ub lh uh
  unfold Wins at *
  unfold scoreClass
  split_ifs <;> grind

/-- The depth-six example has progress endpoints 15 and 17 on identical counts.
The interior lists are respectively `[1,3,5]` and `[3,3,3]`. -/
theorem example_endpoints :
    let e : Evidence := ⟨6, 5, 15, 1, 1⟩
    progressInterval e 3 = (15, 17) ∧
    Summarizes e [0, 6, 1, 3, 5] ∧ Summarizes e [0, 6, 3, 3, 3] ∧
    5 + ([0, 6, 1, 3, 5].map (min 3)).sum = 15 ∧
    5 + ([0, 6, 3, 3, 3].map (min 3)).sum = 17 := by
  simp [Summarizes, progressInterval, acceptedInterval, Evidence.n, Evidence.S, packedClip]

/-- Production boundary fixtures cover depth one, one interior at depth two,
full bins with zero remainder, and extension without any censored observations. -/
theorem boundary_examples :
    acceptedInterval ⟨1, 1, 1, 0, 1⟩ 3 = (1, 3) ∧
    acceptedInterval ⟨2, 1, 1, 0, 0⟩ 1 = (1, 1) ∧
    acceptedInterval ⟨6, 2, 10, 0, 0⟩ 1 = (2, 2) ∧
    acceptedInterval ⟨6, 2, 10, 0, 0⟩ 7 = (10, 10) ∧
    acceptedInterval ⟨6, 2, 3, 0, 0⟩ 3 = (3, 3) := by
  decide

/-- An upper score tie is dominated. A lower tie with a possible strict win is unresolved. -/
theorem score_tie_examples :
    let e : Evidence := ⟨6, 5, 15, 1, 1⟩
    checkedScore true e 3 20 17 = .Dominated ∧ checkedScore true e 3 20 15 = .Unresolved ∧
    checkedScore true e 3 20 14 = .Supported ∧ checkedScore true e 6 20 20 = .Incumbent ∧
    checkedScore true e 6 20 19 = .Invalid ∧ checkedScore false e 3 20 14 = .Invalid := by
  decide

section Trees

variable {α : Type*} [DecidableEq α]

/-- Every nonempty prefix of a selected node is selected. The root is implicit. -/
def PrefixClosed (T : Finset (List α)) : Prop :=
  ∀ v ∈ T, ∀ u : List α, u <+: v → u ≠ [] → u ∈ T

private def prefixes (x : List α) (T : Finset (List α)) : Finset (List α) :=
  (insert [] T).filter (· <+: x)

/-- The longest selected prefix of a trajectory, with the empty root available by default. -/
def deepest (x : List α) (T : Finset (List α)) : List α :=
  x.take ((prefixes x T).sup List.length)

omit [DecidableEq α] in
/-- Two prefixes of a single word at the same depth coincide. -/
theorem prefix_depth_unique {x u v : List α} (hu : u <+: x) (hv : v <+: x)
    (he : u.length = v.length) : u = v :=
  (List.prefix_of_prefix_length_le hu hv he.le).eq_of_length he

/-- The endpoint belongs to the tree with its root adjoined, lies on the path,
and extends every other selected prefix. -/
theorem deepest_spec (x : List α) (T : Finset (List α)) :
    deepest x T ∈ insert [] T ∧ deepest x T <+: x ∧
    ∀ u ∈ insert [] T, u <+: x → u <+: deepest x T := by
  have hn : (prefixes x T).Nonempty := ⟨[], by simp [prefixes]⟩
  obtain ⟨v, hv, he⟩ := Finset.exists_mem_eq_sup _ hn List.length
  obtain ⟨hm, hp⟩ := Finset.mem_filter.mp hv
  have hv' : deepest x T = v := by
    rw [deepest, he]
    exact (List.prefix_iff_eq_take.mp hp).symm
  refine ⟨hv' ▸ hm, hv' ▸ hp, ?_⟩
  intro u hu hux
  exact List.prefix_take_iff.mpr ⟨hux, Finset.le_sup (s := prefixes x T) (f := List.length)
    (Finset.mem_filter.mpr ⟨hu, hux⟩)⟩

/-- Restricting a tree commutes with first recording the old deepest endpoint. -/
theorem deepest_deepest_eq (x : List α) {T U : Finset (List α)} (h : U ⊆ T) :
    deepest (deepest x T) U = deepest x U := by
  obtain ⟨_, p, mx⟩ := deepest_spec x T
  obtain ⟨hm, q, my⟩ := deepest_spec x U
  obtain ⟨hn, r, mz⟩ := deepest_spec (deepest x T) U
  have h₁ := my _ hn (r.trans p)
  have h₂ := mz _ hm (mx _ (Finset.insert_subset_insert [] h hm) q)
  exact h₁.eq_of_length_le h₂.length_le

/-- Feasible depth pairs for one exposure, obtained only from its supported endpoints. -/
def endpointPairs (U endpoints : Finset (List α)) : Finset (ℕ × ℕ) :=
  endpoints.image fun v => (v.length, (deepest v U).length)

/-- Endpoint multiplicities reconstruct the entire retained accepted mass. -/
theorem endpoint_counts_exact (U : Finset (List α)) (endpoints : List (List α)) :
    (endpoints.map (fun v => (deepest v U).length)).sum =
      ∑ v ∈ endpoints.toFinset, endpoints.count v * (deepest v U).length :=
  by simpa only [nsmul_eq_mul, Nat.cast_id, List.count_eq_countP, Bool.beq_eq_decide_eq] using
       Finset.sum_list_map_count endpoints (fun v => (deepest v U).length)

private def hits (T : Finset (List α)) (x : List α) : Finset (List α) :=
  T.filter fun u => u ≠ [] ∧ u <+: x

private theorem card_hits (T : Finset (List α)) (hc : PrefixClosed T) (x : List α) :
    (hits T x).card = (deepest x T).length := by
  obtain ⟨hm, hp, hx⟩ := deepest_spec x T
  have he : (hits T x).image List.length = Finset.Icc 1 (deepest x T).length := by
    ext i
    constructor
    · intro hi
      obtain ⟨u, hu, rfl⟩ := Finset.mem_image.mp hi
      obtain ⟨ht, hn, hux⟩ := Finset.mem_filter.mp hu
      exact Finset.mem_Icc.mpr ⟨List.length_pos_iff.mpr hn,
        (hx _ (Finset.mem_insert_of_mem ht) hux).length_le⟩
    · intro hi
      obtain ⟨hl, hu⟩ := Finset.mem_Icc.mp hi
      let u := (deepest x T).take i
      have hlu : u.length = i := by simp [u, hu]
      have hn : u ≠ [] := fun h => by simp [h] at hlu; omega
      have hux : u <+: deepest x T := List.take_prefix ..
      have ht : deepest x T ∈ T := (Finset.mem_insert.mp hm).resolve_left (fun h => by
        simp [h] at hu; omega)
      exact Finset.mem_image.mpr ⟨u, Finset.mem_filter.mpr
        ⟨hc _ ht _ hux hn, hn, hux.trans hp⟩, hlu⟩
  have hinj : Set.InjOn List.length (↑(hits T x) : Set (List α)) :=
    fun _ ha _ hb h => prefix_depth_unique (Finset.mem_filter.mp ha).2.2
      (Finset.mem_filter.mp hb).2.2 h
  rw [← Finset.card_image_of_injOn hinj, he, Nat.card_Icc]
  omega

/-- How many trajectories visited a particular nonroot node. -/
def hitCount (u : List α) (xs : List (List α)) : ℕ :=
  xs.countP fun x => u ≠ [] ∧ u <+: x

private theorem sum_hitCount (T : Finset (List α)) (xs : List (List α)) :
    ∑ u ∈ T, hitCount u xs = (xs.map (fun x => (hits T x).card)).sum := by
  induction xs with
  | nil => simp [hitCount]
  | cons x xs ih =>
    simp only [hitCount, List.countP_cons, decide_eq_true_eq, Finset.sum_add_distrib,
      List.map_cons, List.sum_cons] at *
    rw [ih, Nat.add_comm]
    simp [hits]

/-- Subtree pruning subtracts exactly the visits to the removed nodes from old accepted mass. -/
theorem hit_counts_exact {T U : Finset (List α)} (hc : PrefixClosed T) (hu : PrefixClosed U)
    (hsub : U ⊆ T) (xs : List (List α)) :
    (xs.map (fun x => (deepest x U).length)).sum =
      (xs.map (fun x => (deepest x T).length)).sum - ∑ u ∈ T \ U, hitCount u xs := by
  rw [sum_hitCount]
  suffices eqn : (xs.map (fun x => (hits (T \ U) x).card)).sum +
      (xs.map (fun x => (deepest x U).length)).sum = (xs.map (fun x => (deepest x T).length)).sum by
    omega
  induction xs with
  | nil => simp
  | cons x xs ih =>
    have hs : hits U x ⊆ hits T x := Finset.filter_subset_filter _ hsub
    have he : hits (T \ U) x = hits T x \ hits U x := by ext; simp [hits]; tauto
    have ha := Finset.card_sdiff_add_card_eq_card hs
    rw [← he, card_hits T hc, card_hits U hu] at ha
    simp only [List.map_cons, List.sum_cons]
    omega

/-- The empty original tree and every pruning of it have only the root endpoint. -/
theorem deepest_empty (x : List α) : deepest x ∅ = [] := by
  simpa using (deepest_spec x ∅).1

/-- Two full endpoints in the same depth histogram can retain opposite ends of an arm. -/
theorem balanced_arm_example :
    let T : Finset (List Bool) := {[false], [true], [false, false], [true, true]}
    let U : Finset (List Bool) := {[true], [true, true]}
    U ⊆ T ∧ (deepest [true, true] T).length = 2 ∧ (deepest [false, false] T).length = 2 ∧
      (deepest [true, true] U).length = 2 ∧ (deepest [false, false] U).length = 0 := by
  decide

end Trees

/-- Bounds of a finite set of retained depths. An empty stratum contributes zero. -/
def finiteBounds (s : Finset ℕ) : ℕ × ℕ :=
  if h : s.Nonempty then (s.min' h, s.max' h) else (0, 0)

private def StratumTotal {β : Type*} (D : Finset β) (n : ℕ) (a : β → ℕ) (v : ℕ) : Prop :=
  ∃ xs : List β, xs.length = n ∧ (∀ x ∈ xs, x ∈ D) ∧ (xs.map a).sum = v

private theorem local_stratum {β : Type*} (D : Finset β) (n : ℕ) (a : β → ℕ)
    (h : 0 < n → D.Nonempty) :
    Exact (StratumTotal D n a) (n * (finiteBounds (D.image a)).1)
      (n * (finiteBounds (D.image a)).2) := by
  by_cases hn : D.Nonempty
  · have hi := hn.image a
    obtain ⟨x, hx, hl⟩ := Finset.mem_image.mp ((D.image a).min'_mem hi)
    obtain ⟨y, hy, hu⟩ := Finset.mem_image.mp ((D.image a).max'_mem hi)
    simp only [finiteBounds, hi, ↓reduceDIte]
    have attain (z : β) (hz : z ∈ D) : StratumTotal D n a (n * a z) :=
      ⟨List.replicate n z, by simp, fun _ hm => (List.mem_replicate.mp hm).2 ▸ hz, by simp⟩
    have bounds {v : ℕ} (hv : StratumTotal D n a v) :
        n * (D.image a).min' hi ≤ v ∧ v ≤ n * (D.image a).max' hi := by
      obtain ⟨xs, hlen, hb, rfl⟩ := hv
      have hs := sum_bounds (xs := xs.map a)
        (l := (D.image a).min' hi) (u := (D.image a).max' hi) (by
          intro w hw
          obtain ⟨z, hz, rfl⟩ := List.mem_map.mp hw
          have hm := Finset.mem_image_of_mem a (hb z hz)
          exact ⟨Finset.min'_le _ _ hm, Finset.le_max' _ _ hm⟩)
      simpa [hlen, Nat.mul_comm n] using hs
    exact ⟨⟨hl ▸ attain x hx, fun _ hv => (bounds hv).1⟩,
      ⟨hu ▸ attain y hy, fun _ hv => (bounds hv).2⟩⟩
  · have hz : n = 0 := by by_contra! hpos; exact hn (h (by omega))
    subst n
    simp only [Nat.zero_mul]
    have ha : StratumTotal D 0 a 0 := ⟨[], by simp⟩
    refine ⟨⟨ha, fun _ _ => Nat.zero_le _⟩, ⟨ha, ?_⟩⟩
    rintro v ⟨xs, hl, _, rfl⟩
    simp [List.length_eq_zero_iff.mp hl]

/-- Independent choices of reachable endpoints in each occupied stratum attain the
count-weighted sum of the stratum minima and the count-weighted sum of the maxima.
The retained-depth function can in particular be the length of the pruned endpoint. -/
theorem stratum_prune_extrema {ι β : Type*} [Fintype ι] (D : ι → Finset β)
    (n : ι → ℕ) (a : β → ℕ) (h : ∀ i, 0 < n i → (D i).Nonempty) :
    Exact (fun v => ∃ xs : ι → List β, (∀ i, (xs i).length = n i ∧ ∀ x ∈ xs i, x ∈ D i) ∧
      (∑ i, ((xs i).map a).sum) = v)
      (∑ i, n i * (finiteBounds ((D i).image a)).1)
      (∑ i, n i * (finiteBounds ((D i).image a)).2) := by
  have he := fun i => local_stratum (D i) (n i) a (h i)
  have attain (b : ι → ℕ) (hb : ∀ i, StratumTotal (D i) (n i) a (b i)) :
      ∃ xs : ι → List β, (∀ i, (xs i).length = n i ∧ ∀ x ∈ xs i, x ∈ D i) ∧
        (∑ i, ((xs i).map a).sum) = ∑ i, b i := by
    choose xs hl hm hs using hb
    exact ⟨xs, fun i => ⟨hl i, hm i⟩, Finset.sum_congr rfl (fun i _ => hs i)⟩
  constructor
  · refine ⟨attain _ (fun i => (he i).1.1), ?_⟩
    rintro _ ⟨xs, hx, rfl⟩
    exact Finset.sum_le_sum fun i _ => (he i).1.2 ⟨xs i, (hx i).1, (hx i).2, rfl⟩
  · refine ⟨attain _ (fun i => (he i).2.1), ?_⟩
    rintro _ ⟨xs, hx, rfl⟩
    exact Finset.sum_le_sum fun i _ => (he i).2.2 ⟨xs i, (hx i).1, (hx i).2, rfl⟩

/-- A DP lookup key records elapsed exposures, accepted sum, zero count, and full count. -/
abbrev CountKey := ℕ × ℕ × ℕ × ℕ

/-- Increment due to one original depth. Early leaves count as full only at height `d`. -/
def keyIncrement (d h : ℕ) : CountKey := (1, h, if h = 0 then 1 else 0, if h = d then 1 else 0)

/-- Joint original count statistics of a sequence of supported endpoint pairs. -/
def countKey (d : ℕ) (ps : List (ℕ × ℕ)) : CountKey :=
  (ps.map (fun p => keyIncrement d p.1)).sum

/-- All aggregate keys and retained totals, before taking extrema at each key. -/
def reachablePairs (d : ℕ) : List (Finset (ℕ × ℕ)) → Finset (CountKey × ℕ)
  | [] => {(0, 0)}
  | D :: Ds => D.biUnion fun p =>
      (reachablePairs d Ds).image fun s => (keyIncrement d p.1 + s.1, p.2 + s.2)

/-- Finite reachability is equivalent to choosing one allowed pair per exposure. -/
theorem reachablePairs_iff (d : ℕ) (Ds : List (Finset (ℕ × ℕ))) (key : CountKey) (v : ℕ) :
    (key, v) ∈ reachablePairs d Ds ↔ ∃ ps : List (ℕ × ℕ),
      List.Forall₂ (fun p D => p ∈ D) ps Ds ∧ countKey d ps = key ∧ (ps.map Prod.snd).sum = v := by
  induction Ds generalizing key v with
  | nil =>
    simp [reachablePairs, countKey, eq_comm]
  | cons D Ds ih =>
    constructor
    · intro h
      obtain ⟨p, hp, hmem⟩ := Finset.mem_biUnion.mp h
      obtain ⟨s, hs, he⟩ := Finset.mem_image.mp hmem
      obtain ⟨ps, hm, hk, hv⟩ := (ih s.1 s.2).1 (by simpa using hs)
      exact ⟨p :: ps, .cons hp hm, by simpa [countKey] using
        (congrArg (keyIncrement d p.1 + ·) hk).trans (congrArg Prod.fst he),
        by simpa using (congrArg (p.2 + ·) hv).trans (congrArg Prod.snd he)⟩
    · rintro ⟨ps, hh, rfl, rfl⟩
      cases hh with
      | cons hp hm =>
        exact Finset.mem_biUnion.mpr ⟨_, hp, Finset.mem_image.mpr
          ⟨_, (ih _ _).2 ⟨_, hm, rfl, rfl⟩, by simp [countKey]⟩⟩

/-- An absent entry denotes infeasibility. A present entry stores two attained extrema. -/
def LookupCorrect (o : Option (ℕ × ℕ)) (P : ℕ → Prop) : Prop :=
  match o with
  | none => ∀ v, ¬ P v
  | some b => Exact P b.1 b.2

private theorem lookup_congr {o : Option (ℕ × ℕ)} {P Q : ℕ → Prop}
    (h : LookupCorrect o P) (he : ∀ v, P v ↔ Q v) : LookupCorrect o Q := by
  rwa [← funext (fun v => propext (he v))]

private def mergeIntervals {β : Type*} (D : Finset β) (b : β → Option (ℕ × ℕ)) :
    Option (ℕ × ℕ) :=
  let s := D.biUnion fun i => (b i).toFinset
  if h : s.Nonempty then
    some ((s.image Prod.fst).min' (h.image _), (s.image Prod.snd).max' (h.image _))
  else none

private theorem merge_correct {β : Type*} (D : Finset β) (b : β → Option (ℕ × ℕ))
    (P : β → ℕ → Prop) (hb : ∀ i ∈ D, LookupCorrect (b i) (P i)) :
    LookupCorrect (mergeIntervals D b) (fun v => ∃ i ∈ D, P i v) := by
  let s := D.biUnion fun i => (b i).toFinset
  have mem (lu : ℕ × ℕ) : lu ∈ s ↔ ∃ i ∈ D, b i = some lu := by
    simp [s, Option.mem_def]
  unfold mergeIntervals
  dsimp only
  split
  next h =>
    change s.Nonempty at h
    have attain {lu : ℕ × ℕ} (hm : lu ∈ s) :
        (∃ i ∈ D, P i lu.1) ∧ ∃ i ∈ D, P i lu.2 := by
      obtain ⟨i, hi, hh⟩ := (mem lu).1 hm
      have ht := hb i hi
      rw [hh] at ht
      exact ⟨⟨i, hi, ht.1.1⟩, ⟨i, hi, ht.2.1⟩⟩
    have bounds {v : ℕ} (hv : ∃ i ∈ D, P i v) :
        (s.image Prod.fst).min' (h.image _) ≤ v ∧ v ≤ (s.image Prod.snd).max' (h.image _) := by
      obtain ⟨i, hi, hv⟩ := hv
      have ht := hb i hi
      cases hh : b i with
      | none => rw [hh] at ht; exact (ht v hv).elim
      | some lu =>
        rw [hh] at ht
        have hm := (mem lu).2 ⟨i, hi, hh⟩
        exact ⟨(Finset.min'_le _ _ (Finset.mem_image_of_mem Prod.fst hm)).trans (ht.1.2 hv),
          (ht.2.2 hv).trans (Finset.le_max' _ _ (Finset.mem_image_of_mem Prod.snd hm))⟩
    obtain ⟨lo, hlo, elo⟩ := Finset.mem_image.mp ((s.image Prod.fst).min'_mem (h.image _))
    obtain ⟨hi, hhi, ehi⟩ := Finset.mem_image.mp ((s.image Prod.snd).max'_mem (h.image _))
    exact ⟨⟨elo ▸ (attain hlo).1, fun _ hv => (bounds hv).1⟩,
      ⟨ehi ▸ (attain hhi).2, fun _ hv => (bounds hv).2⟩⟩
  next h =>
    rintro v ⟨i, hi, hv⟩
    have ht := hb i hi
    cases hh : b i with
    | none => rw [hh] at ht; exact ht v hv
    | some lu => exact h ⟨lu, (mem lu).2 ⟨i, hi, hh⟩⟩

private def transition (d : ℕ) (prev : CountKey → Option (ℕ × ℕ)) (key : CountKey)
    (p : ℕ × ℕ) : Option (ℕ × ℕ) :=
  let inc := keyIncrement d p.1
  if inc + (key - inc) = key then
    (prev (key - inc)).map fun b => (p.2 + b.1, p.2 + b.2)
  else none

/-- Dynamic programming lookup at a fixed exposure/count key. Each allowed pair shifts
a predecessor interval. Merging keeps only the smallest lower and largest upper bound. -/
def pruneDP (d : ℕ) : List (Finset (ℕ × ℕ)) → CountKey → Option (ℕ × ℕ)
  | [], key => if key = 0 then some (0, 0) else none
  | D :: Ds, key => mergeIntervals D (transition d (pruneDP d Ds) key)

private theorem transition_correct (d : ℕ) (p : ℕ × ℕ) (key : CountKey)
    (prev : CountKey → Option (ℕ × ℕ)) (states : Finset (CountKey × ℕ))
    (h : ∀ t, LookupCorrect (prev t) (fun v => (t, v) ∈ states)) :
    LookupCorrect (transition d prev key p) (fun v => ∃ s ∈ states,
      keyIncrement d p.1 + s.1 = key ∧ p.2 + s.2 = v) := by
  let inc := keyIncrement d p.1
  have reduce {s : CountKey × ℕ} (he : inc + s.1 = key) : key - inc = s.1 := by
    rw [← he]
    ext <;> simp
  unfold transition
  dsimp only
  split
  next he =>
    have spec (v : ℕ) : (∃ w, (key - inc, w) ∈ states ∧ p.2 + w = v) ↔
        ∃ s ∈ states, inc + s.1 = key ∧ p.2 + s.2 = v := by
      constructor
      · rintro ⟨w, hw, rfl⟩; exact ⟨_, hw, he, rfl⟩
      · rintro ⟨s, hs, hk, rfl⟩; exact ⟨s.2, by simpa [reduce hk] using hs, rfl⟩
    apply lookup_congr (he := spec)
    have ht := h (key - inc)
    change LookupCorrect ((prev (key - inc)).map _) _
    cases eqn : prev (key - inc) with
    | none =>
      rw [eqn] at ht
      rintro _ ⟨w, hw, rfl⟩
      exact ht w hw
    | some lu =>
      rw [eqn] at ht
      constructor
      · refine ⟨⟨_, ht.1.1, rfl⟩, ?_⟩
        rintro _ ⟨w, hw, rfl⟩
        exact Nat.add_le_add_left (ht.1.2 hw) _
      · refine ⟨⟨_, ht.2.1, rfl⟩, ?_⟩
        rintro _ ⟨w, hw, rfl⟩
        exact Nat.add_le_add_left (ht.2.2 hw) _
  next he =>
    rintro _ ⟨s, _, hk, rfl⟩
    exact he ((congrArg (inc + ·) (reduce hk)).trans hk)

/-- The optional DP lookup is absent exactly for infeasible keys. For feasible keys,
both stored bounds belong to the reachable set and bound every reachable retained total. -/
theorem pruneDP_correct (d : ℕ) (Ds : List (Finset (ℕ × ℕ))) (key : CountKey) :
    LookupCorrect (pruneDP d Ds key) (fun v => (key, v) ∈ reachablePairs d Ds) := by
  induction Ds generalizing key with
  | nil =>
    by_cases he : key = 0
    · subst key
      simp [pruneDP, LookupCorrect, Exact, reachablePairs, IsLeast, IsGreatest,
        lowerBounds, upperBounds]
    · simp [pruneDP, he, LookupCorrect, reachablePairs]
  | cons D Ds ih =>
    apply lookup_congr (merge_correct D _ _ (fun p _ => transition_correct d p key _ _ ih))
    intro v
    simp [reachablePairs, Prod.ext_iff]

private theorem repeated_choices {β : Type*} (D : Finset β) (n : ℕ) (ps : List β) :
    List.Forall₂ (fun p s => p ∈ s) ps (List.replicate n D) ↔
      ps.length = n ∧ ∀ p ∈ ps, p ∈ D := by
  induction n generalizing ps with
  | zero => cases ps <;> simp
  | succ n ih =>
    cases ps with
    | nil => simp [List.replicate_succ]
    | cons p ps => simp [List.replicate_succ, ih, and_left_comm]

/-- For identical exposure sets, reachability is exactly a length-constrained population
of members of that one set with the given original counts and retained total. -/
theorem homogeneous_reachable (d n : ℕ) (D : Finset (ℕ × ℕ)) (key : CountKey) (v : ℕ) :
    (key, v) ∈ reachablePairs d (List.replicate n D) ↔ ∃ ps : List (ℕ × ℕ),
      (ps.length = n ∧ ∀ p ∈ ps, p ∈ D) ∧ countKey d ps = key ∧ (ps.map Prod.snd).sum = v := by
  simp only [reachablePairs_iff, repeated_choices]

private theorem key_stats (d : ℕ) (ps : List (ℕ × ℕ)) :
    countKey d ps = (ps.length, (ps.map Prod.fst).sum,
      (ps.map Prod.fst).count 0, (ps.map Prod.fst).count d) := by
  induction ps with
  | nil => rfl
  | cons p ps ih =>
    change keyIncrement d p.1 + countKey d ps = _
    rw [ih]
    simp [keyIncrement, Prod.mk_add_mk, List.count_cons, Nat.add_comm]

/-- All feasible (original, retained) depths on a freely realizable truncated chain. -/
def chainPairs (d k : ℕ) : Finset (ℕ × ℕ) :=
  (Finset.range (d + 1)).image fun x => (x, min k x)

private theorem mem_chain {d k : ℕ} {p : ℕ × ℕ} :
    p ∈ chainPairs d k ↔ p.1 ≤ d ∧ p.2 = min k p.1 := by
  obtain ⟨x, y⟩ := p
  simp [chainPairs, eq_comm]

/-- At a truncated chain the finite DP fiber equals the full latent-population fiber. -/
theorem chain_reachable_iff (e : Evidence) {k : ℕ} (hk : k ≤ e.d) (v : ℕ) :
    ((e.R, e.A, e.Z, e.F), v) ∈ reachablePairs e.d (List.replicate e.R (chainPairs e.d k)) ↔
      Attainable e k v := by
  rw [homogeneous_reachable, truncation_iff hk]
  constructor
  · rintro ⟨ps, ⟨hn, hm⟩, ht, rfl⟩
    rw [key_stats] at ht
    simp only [Prod.mk.injEq] at ht
    obtain ⟨_, hs, hz, hf⟩ := ht
    refine ⟨ps.map Prod.fst, ⟨by simpa using hn, ?_, hs, hz, hf⟩, ?_⟩
    · intro x hx
      obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hx
      exact (mem_chain.mp (hm p hp)).1
    · rw [List.map_map]
      exact congrArg List.sum (List.map_congr_left fun p hp => (mem_chain.mp (hm p hp)).2.symm)
  · rintro ⟨xs, h, rfl⟩
    let ps := xs.map fun x => (x, min k x)
    have hfst : ps.map Prod.fst = xs := by simp [ps, List.map_map, Function.comp_def]
    refine ⟨ps, ⟨by simpa [ps] using h.1, ?_⟩, ?_, ?_⟩
    · intro p hp
      obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hp
      exact mem_chain.mpr ⟨h.2.1 x hx, rfl⟩
    · rw [key_stats, hfst]
      simp [ps, h.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2]
    · simp [ps, List.map_map, Function.comp_def]

/-- On a freely realizable chain, the optional DP returns exactly the production
truncation formulas, including the depth-two and equal-depth branches. -/
theorem pruneDP_chain {e : Evidence} (hd : 0 < e.d) (hv : ValidCounts e) {k : ℕ}
    (hk : 0 < k) (hle : k ≤ e.d) :
    pruneDP e.d (List.replicate e.R (chainPairs e.d k)) (e.R, e.A, e.Z, e.F) =
      some (acceptedInterval e k) := by
  have ht := lookup_congr (pruneDP_correct e.d (List.replicate e.R (chainPairs e.d k))
    (e.R, e.A, e.Z, e.F)) (chain_reachable_iff e hle)
  have hx := acceptedInterval_exact hd hv hk
  cases h : pruneDP e.d (List.replicate e.R (chainPairs e.d k)) (e.R, e.A, e.Z, e.F) with
  | none => rw [h] at ht; exact (ht _ hx.1.1).elim
  | some lu =>
    rw [h] at ht
    exact congrArg some (Prod.ext (ht.1.unique hx.1) (ht.2.unique hx.2))

private theorem endpoint_choices {α : Type*} [DecidableEq α] (U : Finset (List α))
    (Ds : List (Finset (List α))) (ps : List (ℕ × ℕ)) :
    List.Forall₂ (fun p s => p ∈ s) ps (Ds.map (endpointPairs U)) ↔
      ∃ xs : List (List α), List.Forall₂ (fun x s => x ∈ s) xs Ds ∧
        xs.map (fun x => (x.length, (deepest x U).length)) = ps := by
  induction Ds generalizing ps with
  | nil => simp [eq_comm]
  | cons D Ds ih =>
    cases ps with
    | nil => simp [List.forall₂_cons_right_iff]
    | cons p ps =>
      simp only [List.map_cons, List.forall₂_cons]
      constructor
      · rintro ⟨hp, hr⟩
        obtain ⟨x, hx, rfl⟩ := Finset.mem_image.mp hp
        obtain ⟨xs, hm, rfl⟩ := (ih _).1 hr
        exact ⟨x :: xs, .cons hx hm, rfl⟩
      · rintro ⟨xs, hr, he⟩
        cases hr with
        | cons hx hm =>
          obtain ⟨rfl, rfl⟩ := List.cons.inj he
          exact ⟨Finset.mem_image_of_mem _ hx, (ih _).2 ⟨_, hm, rfl⟩⟩

/-- For exposure-specific endpoint supports, each attained DP bound has a population
of actual allowed endpoints, including the root whenever it lies in the support. -/
theorem pruneDP_endpoints {α : Type*} [DecidableEq α] (d : ℕ) (U : Finset (List α))
    (Ds : List (Finset (List α))) (key : CountKey) :
    LookupCorrect (pruneDP d (Ds.map (endpointPairs U)) key) (fun v =>
      ∃ xs : List (List α), List.Forall₂ (fun x s => x ∈ s) xs Ds ∧
        countKey d (xs.map (fun x => (x.length, (deepest x U).length))) = key ∧
        (xs.map (fun x => (deepest x U).length)).sum = v) := by
  apply lookup_congr (pruneDP_correct ..)
  intro v
  rw [reachablePairs_iff]
  constructor
  · rintro ⟨ps, hp, hk, hv⟩
    obtain ⟨xs, hm, rfl⟩ := (endpoint_choices U Ds ps).1 hp
    exact ⟨xs, hm, hk, by simpa [List.map_map, Function.comp_def] using hv⟩
  · rintro ⟨xs, hm, hk, rfl⟩
    exact ⟨_, (endpoint_choices U Ds _).2 ⟨xs, hm, rfl⟩, hk,
      by simp [List.map_map, Function.comp_def]⟩

/-- A height-zero tree has only the root. Every run then has zero retained depth,
and the original zero and full counts both equal the exposure. -/
theorem pruneDP_empty_tree (n : ℕ) :
    pruneDP 0 (List.replicate n {(0, 0)}) (n, 0, n, n) = some (0, 0) := by
  have he (v : ℕ) :
      ((n, 0, n, n), v) ∈ reachablePairs 0 (List.replicate n {(0, 0)}) ↔ v = 0 := by
    rw [homogeneous_reachable]
    constructor
    · rintro ⟨ps, ⟨_, hm⟩, _, rfl⟩
      have hz : ps.map Prod.snd = ps.map (fun _ => 0) := by
        apply List.map_congr_left
        intro p hp
        rw [Finset.mem_singleton.mp (hm p hp)]
      simp [hz, List.map_const']
    · rintro rfl
      refine ⟨List.replicate n (0, 0), ⟨by simp, ?_⟩, ?_, by simp⟩
      · intro p hp; simpa using (List.mem_replicate.mp hp).2
      · simp [key_stats]
  have ht := lookup_congr (pruneDP_correct ..) he
  cases h : pruneDP 0 (List.replicate n {(0, 0)}) (n, 0, n, n) with
  | none => rw [h] at ht; exact (ht 0 rfl).elim
  | some lu =>
    rw [h] at ht
    exact congrArg some (Prod.ext ht.1.1 ht.2.1)

end MLResearch.MTPSurvivalInterval
