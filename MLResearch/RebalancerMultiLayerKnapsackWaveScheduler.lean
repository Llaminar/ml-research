/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import Mathlib.Basic.Real.Basic
import Mathlib.Data.List.Sort
import Mathlib.Data.List.Perm.Subperm
import Mathlib.Data.List.Infix
import Mathlib.Algebra.Order.BigOperators.Group.List
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Exact selection of disjoint layer plans under one or two wave budgets

Layer options represent complete transactions, including indivisible cohorts.
All DP quantities are integral. The two supporting prices may be real.
-/

namespace MLResearch.RebalancerMultiLayerKnapsackWaveScheduler

variable {α β : Type}

/-- Positional membership requires exactly one choice for every menu. -/
def Valid (ms : List (List α)) (xs : List α) : Prop :=
  List.Forall₂ (fun m p => p ∈ m) ms xs

/-- Aggregate one coordinate of a wave. -/
def total [AddMonoid β] (f : α → β) (xs : List α) : β := (xs.map f).sum

/-- Maximum score on a finite menu, defaulting to zero on the empty list. -/
def best [LinearOrder β] [Zero β] (m : List α) (f : α → β) : β :=
  (m.map f).max?.getD 0

private theorem best_spec [LinearOrder β] [Zero β] {m : List α} (h : m ≠ []) (f : α → β) :
    ∃ p ∈ m, f p = best m f ∧ ∀ q ∈ m, f q ≤ f p := by
  unfold best
  cases he : (m.map f).max? with
  | none => simp [List.max?_eq_none_iff, h] at he
  | some b =>
    obtain ⟨hb, hu⟩ := List.max?_eq_some_iff.mp he
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hb
    exact ⟨p, hp, rfl, fun q hq => hu _ (List.mem_map_of_mem hq)⟩

private theorem le_best [LinearOrder β] [Zero β] {m : List α} {p : α} (hp : p ∈ m)
    (f : α → β) : f p ≤ best m f := by
  obtain ⟨q, _, he, hu⟩ := best_spec (List.ne_nil_of_mem hp) f
  exact (hu p hp).trans_eq he

section Kernel

private abbrev Table := Array (Array ℕ)

private def build (S I : ℕ) (f : ℕ → ℕ → ℕ) : Table :=
  Array.ofFn fun s : Fin (S + 1) => Array.ofFn fun i : Fin (I + 1) => f s i

private def readCell (a : Table) (s i : ℕ) : ℕ :=
  if h : s < a.size then if k : i < a[s].size then a[s][i] else 0 else 0

private theorem read_build {S I s i : ℕ} (hs : s ≤ S) (hi : i ≤ I) (f : ℕ → ℕ → ℕ) :
    readCell (build S I f) s i = f s i := by
  simp [readCell, build, Array.getElem_ofFn, Nat.lt_succ_of_le hs, Nat.lt_succ_of_le hi]

variable (w e v : α → ℕ) (S I : ℕ)

private def fits (m : List α) (s i : ℕ) : List α :=
  m.filter fun p => decide (w p ≤ s ∧ e p ≤ i)

-- Materialize each suffix once. The single-budget instance has one exposure column.
private def rows : List (List α) → Table
  | [] => build S I fun _ _ => 0
  | m :: ms =>
    let prev := rows ms
    build S I fun s i =>
      best (fits w e m s i) fun p => v p + readCell prev (s - w p) (i - e p)

private theorem upper {ms : List (List α)} {xs : List α} (hx : Valid ms xs)
    {s i : ℕ} (hs : s ≤ S) (hi : i ≤ I) (hw : total w xs ≤ s) (he : total e xs ≤ i) :
    total v xs ≤ readCell (rows w e v S I ms) s i := by
  induction hx generalizing s i with
  | nil => simp [total]
  | @cons m p ms xs hp _ ih =>
    simp only [total, List.map_cons, List.sum_cons] at hw he ⊢
    rw [rows, read_build hs hi]
    have hmem : p ∈ fits w e m s i := by simp [fits, hp]; omega
    refine le_trans ?_ (le_best hmem _)
    exact Nat.add_le_add_left (ih (by omega) (by omega) (by unfold total; omega)
      (by unfold total; omega)) _

private theorem attain (z : α) (hw : w z = 0) (he : e z = 0) (ms : List (List α))
    (hz : ∀ m ∈ ms, z ∈ m) {s i : ℕ} (hs : s ≤ S) (hi : i ≤ I) :
    ∃ xs, Valid ms xs ∧ total w xs ≤ s ∧ total e xs ≤ i ∧
      total v xs = readCell (rows w e v S I ms) s i := by
  induction ms generalizing s i with
  | nil => exact ⟨[], .nil, Nat.zero_le _, Nat.zero_le _, by rw [rows, read_build hs hi]; rfl⟩
  | cons m ms ih =>
    have hm : z ∈ fits w e m s i := by simp [fits, hw, he, hz m (by simp)]
    rw [rows, read_build hs hi]
    obtain ⟨p, hp, hval, _⟩ := best_spec (List.ne_nil_of_mem hm)
      (fun p => v p + readCell (rows w e v S I ms) (s - w p) (i - e p))
    simp only [fits, List.mem_filter, decide_eq_true_eq] at hp
    obtain ⟨xs, hxs, h₁, h₂, h₃⟩ := ih (fun a ha => hz a (by simp [ha]))
      (s := s - w p) (i := i - e p) (by omega) (by omega)
    refine ⟨p :: xs, .cons hp.1 hxs, ?_, ?_, ?_⟩
    · change w p + total w xs ≤ s
      omega
    · change e p + total e xs ≤ i
      omega
    · change v p + total v xs = _
      rw [h₃]
      exact hval

end Kernel

/-- Each pair gives the slot count and the nonnegative net value. -/
abbrev LayerMenu := List (ℕ × ℕ)

/-- A proposed wave, checked against the layer sequence by `Valid`. -/
abbrev Choice := List (ℕ × ℕ)

/-- Slots consumed across all layers. -/
def choiceWeight (xs : Choice) : ℕ := total Prod.fst xs

/-- Sum of selected transaction values. -/
def choiceValue (xs : Choice) : ℕ := total Prod.snd xs

/-- Every layer may remain idle. -/
def Idle (ms : List LayerMenu) : Prop := ∀ m ∈ ms, (0, 0) ∈ m

/-- Bottom-up multi-choice knapsack with columns zero through S inclusive. -/
def mckpDP (ms : List LayerMenu) (S : ℕ) : ℕ :=
  readCell (rows Prod.fst (fun _ => 0) Prod.snd S 0 ms) S 0

variable {ms ns : List LayerMenu} {xs : Choice} {S T : ℕ}

/-- Every feasible wave is bounded above by the final cell. -/
theorem mckp_sound (hx : Valid ms xs) (hw : choiceWeight xs ≤ S) :
    choiceValue xs ≤ mckpDP ms S := by
  exact upper Prod.fst (fun _ => 0) Prod.snd S 0 hx le_rfl le_rfl hw (by simp [total])

/-- A no-op in each menu ensures that the final value has a feasible witness. -/
theorem mckp_attained (h : Idle ms) (S : ℕ) :
    ∃ xs, Valid ms xs ∧ choiceWeight xs ≤ S ∧ choiceValue xs = mckpDP ms S := by
  obtain ⟨ys, hy, hw, _, hv⟩ :=
    attain Prod.fst (fun _ => 0) Prod.snd S 0 (0, 0) rfl rfl ms h le_rfl le_rfl
  exact ⟨ys, hy, hw, hv⟩

/-- Bellman equation for final cells of separately sized tables. -/
theorem mckp_step {m : LayerMenu} (h : Idle (m :: ms)) (S : ℕ) :
    mckpDP (m :: ms) S = best (m.filter fun p => decide (p.1 ≤ S))
      (fun p => p.2 + mckpDP ms (S - p.1)) := by
  apply le_antisymm
  · obtain ⟨ys, hy, hw, hv⟩ := mckp_attained h S
    rw [← hv]
    cases hy with
    | @cons _ p _ ps hp ht =>
      change p.1 + choiceWeight ps ≤ S at hw
      have hm : p ∈ m.filter (fun q => decide (q.1 ≤ S)) := by simp [hp]; omega
      exact (Nat.add_le_add_left (mckp_sound ht (S := S - p.1) (by omega)) p.2).trans
        (le_best hm (fun q => q.2 + mckpDP ms (S - q.1)))
  · have hm : (0,0) ∈ m.filter (fun p => decide (p.1 ≤ S)) := by simp [h m (by simp)]
    obtain ⟨p, hp, he, _⟩ := best_spec (List.ne_nil_of_mem hm)
      (fun q => q.2 + mckpDP ms (S - q.1))
    simp only [List.mem_filter, decide_eq_true_eq] at hp
    obtain ⟨ys, hy, hw, hv⟩ := mckp_attained (ms := ms)
      (fun t ht => h t (by simp [ht])) (S - p.1)
    rw [← he, ← hv]
    exact mckp_sound (xs := p :: ys) (.cons hp.1 hy) (by change p.1 + choiceWeight ys ≤ S; omega)

/-- Increasing the pool preserves every earlier witness. -/
theorem mckp_mono (h : Idle ms) (hst : S ≤ T) : mckpDP ms S ≤ mckpDP ms T := by
  obtain ⟨ys, hy, hw, hv⟩ := mckp_attained h S
  exact hv.symm.le.trans (mckp_sound hy (hw.trans hst))


/-- No layers have no benefit, even with a positive budget. -/
theorem mckp_nil (S : ℕ) : mckpDP [] S = 0 := by
  unfold mckpDP
  rw [rows, read_build le_rfl le_rfl]

/-- A free positive plan would invalidate the zero-capacity shortcut. -/
theorem mckp_zero (h : Idle ms)
    (hf : ∀ m ∈ ms, ∀ p ∈ m, p.1 = 0 → p.2 = 0) : mckpDP ms 0 = 0 := by
  obtain ⟨ys, hy, hw, hv⟩ := mckp_attained h 0
  rw [← hv]
  clear h hv
  induction hy with
  | nil => rfl
  | @cons m p ms ys hp _ ih =>
    change p.1 + choiceWeight ys ≤ 0 at hw
    change p.2 + choiceValue ys = 0
    rw [hf m (by simp) p hp (by omega),
      ih (fun a ha => hf a (by simp [ha])) (by omega), zero_add]

/-- Combining independent optimal waves can only improve on a fixed partition. -/
theorem mckp_superadditive (h : Idle ms) (g : Idle ns) (S T : ℕ) :
    mckpDP ms S + mckpDP ns T ≤ mckpDP (ms ++ ns) (S + T) := by
  obtain ⟨x, hx, wx, vx⟩ := mckp_attained h S
  obtain ⟨y, hy, wy, vy⟩ := mckp_attained g T
  have hj : Valid (ms ++ ns) (x ++ y) := by
    clear h wx vx
    induction hx with
    | nil => exact hy
    | cons hp _ ih => exact .cons hp ih
  rw [← vx, ← vy]
  simpa [choiceValue, total] using mckp_sound hj (S := S + T)
    (by simpa [choiceWeight, total] using Nat.add_le_add wx wy)

private theorem split_wave (ms : List LayerMenu) (h : Valid (ms ++ ns) xs) :
    ∃ x y, xs = x ++ y ∧ Valid ms x ∧ Valid ns y := by
  induction ms generalizing xs with
  | nil => exact ⟨[], xs, rfl, .nil, h⟩
  | cons m ms ih =>
    cases h with
    | @cons _ p _ ps hp ht =>
      obtain ⟨x, y, rfl, hx, hy⟩ := ih ht
      exact ⟨p :: x, y, rfl, .cons hp hx, hy⟩

/-- Giving both subproblems the full pool is an upper bound on their union. -/
theorem mckp_subadditive (h : Idle (ms ++ ns)) (S : ℕ) :
    mckpDP (ms ++ ns) S ≤ mckpDP ms S + mckpDP ns S := by
  obtain ⟨ys, hy, hw, hv⟩ := mckp_attained h S
  obtain ⟨x, y, rfl, hx, hy'⟩ := split_wave ms hy
  have ht : choiceWeight x + choiceWeight y ≤ S := by simpa [choiceWeight, total] using hw
  rw [← hv]
  simpa [choiceValue, total] using Nat.add_le_add (mckp_sound hx (S := S) (by omega))
    (mckp_sound hy' (S := S) (by omega))

/-- Number of membership tests in the per-cell resource filters. -/
def transitions (ms : List LayerMenu) (S : ℕ) : ℕ :=
  (ms.map fun m => (S + 1) * m.length).sum

/-- Uniform upper bound on menu scans, including the zero-capacity column. -/
theorem transition_bound {M : ℕ} (h : ∀ m ∈ ms, m.length ≤ M) (S : ℕ) :
    transitions ms S ≤ ms.length * (S + 1) * M := by
  induction ms with
  | nil => simp [transitions]
  | cons m ms ih =>
    change (S + 1) * m.length + transitions ms S ≤ _
    rw [List.length_cons, Nat.succ_mul ms.length, Nat.add_mul _ (S + 1) M, Nat.add_comm _ ((S + 1) * M)]
    exact Nat.add_le_add (Nat.mul_le_mul_left _ (h _ (by simp))) (ih (fun a ha => h a (by simp [ha])))

/-- At most 4080 tests for the specified QFN menu envelope. -/
theorem qfn_transition_bound (hl : ms.length = 48) (h : ∀ m ∈ ms, m.length ≤ 5) :
    transitions ms 16 ≤ 4080 := by
  simpa [hl] using transition_bound h 16

section Separation

/-- First fit over independent nonempty offers already sorted by the heuristic. -/
def orderedPack : Choice → ℕ → ℕ
  | [], _ => 0
  | (w, v) :: ps, s =>
    if w ≤ s then v + orderedPack ps (s - w) else orderedPack ps s

/-- Supply each independent offer with the option to decline. -/
def offers (ps : Choice) : List LayerMenu := ps.map fun p => [(0, 0), p]

/-- Taking both pairs raises the score by 60 percent over the raw four-slot winner. -/
theorem wide_cycle_loss :
    let ps : Choice := [(4,10), (2,8), (2,8)]
    orderedPack ps 4 = 10 ∧ mckpDP (offers ps) 4 = 16 := by
  decide

/-- Even whole-plan density can strand one slot, despite 7/2 exceeding 10/3. -/
theorem density_loss :
    let ps : Choice := [(2,7), (3,10)]
    7 * 3 > 10 * 2 ∧ orderedPack ps 3 = 7 ∧ mckpDP (offers ps) 3 = 10 := by
  decide

/-- Spend the next unit on the better exposed head of two marginal lists. -/
def nextSlot : ℕ → List ℕ → List ℕ → ℕ
  | 0, _, _ => 0
  | n + 1, [], ys => (ys.take (n + 1)).sum
  | n + 1, xs, [] => (xs.take (n + 1)).sum
  | n + 1, a :: xs, b :: ys =>
    if b ≤ a then a + nextSlot n xs (b :: ys) else b + nextSlot n (a :: xs) ys

/-- Next-slot greedy spends one slot on four and cannot complete the cohort. -/
theorem tied_cohort_loss :
    nextSlot 2 [0,10] [4] = 4 ∧
    mckpDP [[(0,0),(1,0),(2,10)], [(0,0),(1,4)]] 2 = 10 := by
  decide

private theorem offer_idle (ps : Choice) : Idle (offers ps) := by
  intro m hm
  obtain ⟨p, _, rfl⟩ := List.mem_map.mp hm
  simp

private theorem pair_bound {n v : ℕ}
    (h : Valid (offers (List.replicate n (2,v))) xs) :
    choiceValue xs ≤ n * v ∧ (choiceWeight xs = 0 → choiceValue xs = 0) := by
  induction n generalizing xs with
  | zero =>
    cases h
    simp [choiceValue, total]
  | succ n ih =>
    rw [List.replicate_succ] at h
    cases h with
    | @cons _ p _ ps hp ht =>
      obtain ⟨h₁, h₂⟩ := ih ht
      change p.2 + choiceValue ps ≤ _ ∧ (p.1 + choiceWeight ps = 0 → p.2 + choiceValue ps = 0)
      rw [Nat.succ_mul]
      change p ∈ [(0,0),(2,v)] at hp
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with rfl | rfl <;> simp only <;> omega

/-- At S = 2n the ratio is exactly n·v/(v+1), tending to S/2 as v grows. -/
theorem raw_family (n v : ℕ) (h : v + 1 ≤ n * v) :
    let ps := (2*n, v+1) :: List.replicate n (2,v)
    orderedPack ps (2*n) = v + 1 ∧ mckpDP (offers ps) (2*n) = n*v := by
  have hp : orderedPack (List.replicate n (2,v)) 0 = 0 := by
    clear h
    induction n with
    | zero => rfl
    | succ k ih => simp [List.replicate_succ, orderedPack, ih]
  refine ⟨by simp [orderedPack, hp], le_antisymm ?_ ?_⟩
  · obtain ⟨ys, hy, hw, hv⟩ := mckp_attained
      (offer_idle ((2*n, v+1) :: List.replicate n (2,v))) (2*n)
    rw [← hv]
    cases hy with
    | @cons _ p _ ps hm ht =>
      obtain ⟨h₁, h₂⟩ := pair_bound ht
      change p ∈ [(0,0),(2*n,v+1)] at hm
      change p.1 + choiceWeight ps ≤ _ at hw
      change p.2 + choiceValue ps ≤ _
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
      rcases hm with rfl | rfl <;> simp only at hw ⊢ <;> omega
  · have hall (k : ℕ) : Valid (offers (List.replicate k (2,v))) (List.replicate k (2,v)) := by
      induction k with
      | zero => exact .nil
      | succ j ih =>
        rw [List.replicate_succ]
        exact .cons (by simp) ih
    have hw : choiceWeight ((0,0) :: List.replicate n (2,v)) ≤ 2*n := by
      simp [choiceWeight, total, List.sum_replicate, Nat.mul_comm]
    simpa [choiceValue, total, List.sum_replicate] using
      mckp_sound (ms := offers ((2*n,v+1) :: List.replicate n (2,v)))
        (.cons (by simp) (hall n)) hw

end Separation

section Concave

/-- All unit-slot prefixes of one marginal list, including the empty prefix. -/
def prefixMenu (as : List ℕ) : LayerMenu := as.inits.map fun t => (t.length, t.sum)

/-- Sorting every marginal together ignores layer boundaries. -/
def ranked (ls : List (List ℕ)) : List ℕ := ls.flatten.mergeSort fun a b => decide (b ≤ a)

/-- Exchange a skipped head for the first selected entry, then recurse on the tail. -/
theorem prefix_exchange {as bs : List ℕ} (ho : as.Pairwise (· ≥ ·)) (hb : bs.Sublist as)
    (h : bs.length ≤ S) : bs.sum ≤ (as.take S).sum := by
  induction as generalizing bs S with
  | nil =>
    have : bs = [] := by simpa using hb
    simp [this]
  | cons a as ih =>
    cases bs with
    | nil => simp
    | cons b bs =>
      cases S with
      | zero => simp at h
      | succ S =>
        obtain ⟨hh, ht⟩ := List.pairwise_cons.mp ho
        have hx : b ≤ a ∧ bs.Sublist as := by
          rcases List.sublist_cons_iff.mp hb with hsub | ⟨r, hr, hs⟩
          · exact ⟨hh b (hsub.subset (by simp)), (List.sublist_cons_self b bs).trans hsub⟩
          · cases hr
            exact ⟨le_rfl, hs⟩
        exact Nat.add_le_add hx.1 (ih ht hx.2 (Nat.le_of_succ_le_succ h))

private theorem prefix_idle (ls : List (List ℕ)) : Idle (ls.map prefixMenu) := by
  intro m hm
  obtain ⟨as, _, rfl⟩ := List.mem_map.mp hm
  exact List.mem_map.mpr ⟨[], (List.mem_inits ..).mpr List.nil_prefix, rfl⟩

private theorem flatten_choice (ls : List (List ℕ)) (hx : Valid (ls.map prefixMenu) xs) :
    ∃ ys : List ℕ, ys.Sublist ls.flatten ∧ ys.length = choiceWeight xs ∧
      ys.sum = choiceValue xs := by
  induction ls generalizing xs with
  | nil =>
    cases hx
    exact ⟨[], .slnil, rfl, rfl⟩
  | cons as ls ih =>
    cases hx with
    | @cons _ p _ ps hp ht =>
      obtain ⟨t, ht', rfl⟩ := List.mem_map.mp hp
      obtain ⟨ys, hy, hl, hv⟩ := ih ht
      exact ⟨t ++ ys, ((List.mem_inits ..).mp ht').sublist.append hy,
        by rw [List.length_append, hl]; rfl, by rw [List.sum_append, hv]; rfl⟩

private theorem realize (ls : List (List ℕ)) (ho : ∀ as ∈ ls, List.Pairwise (· ≥ ·) as)
    {ys : List ℕ} (hy : ys.Sublist ls.flatten) :
    ∃ xs, Valid (ls.map prefixMenu) xs ∧ choiceWeight xs = ys.length ∧ ys.sum ≤ choiceValue xs := by
  induction ls generalizing ys with
  | nil =>
    have : ys = [] := by simpa using hy
    subst ys
    exact ⟨[], .nil, rfl, le_rfl⟩
  | cons as ls ih =>
    rw [List.flatten_cons] at hy
    obtain ⟨a, b, rfl, ha, hb⟩ := List.sublist_append_iff.mp hy
    obtain ⟨ps, hp, hw, hv⟩ := ih (fun t ht => ho t (by simp [ht])) hb
    let t := as.take a.length
    refine ⟨(t.length, t.sum) :: ps, .cons (List.mem_map.mpr
      ⟨t, (List.mem_inits ..).mpr (List.take_prefix ..), rfl⟩) hp, ?_, ?_⟩
    · change t.length + choiceWeight ps = _
      rw [hw, List.length_append, List.length_take, min_eq_left ha.length_le]
    · rw [List.sum_append]
      exact Nat.add_le_add (prefix_exchange (ho as (by simp)) ha le_rfl) hv

/-- For diminishing nonnegative unit gains the global top S is feasible and exact,
including ties and budgets larger than the total number of increments. -/
theorem concave_greedy (ls : List (List ℕ)) (ho : ∀ as ∈ ls, List.Pairwise (· ≥ ·) as)
    (S : ℕ) : mckpDP (ls.map prefixMenu) S = ((ranked ls).take S).sum := by
  have perm : (ranked ls).Perm ls.flatten := List.mergeSort_perm _ _
  have ord : (ranked ls).Pairwise (· ≥ ·) := by
    have hh := List.pairwise_mergeSort (le := fun a b : ℕ => decide (b ≤ a))
      (by simp; omega) (by simp; omega) ls.flatten
    simpa [ranked, ge_iff_le] using hh
  apply le_antisymm
  · obtain ⟨ps, hp, hw, hv⟩ := mckp_attained (prefix_idle ls) S
    obtain ⟨ys, hy, hl, hs⟩ := flatten_choice ls hp
    obtain ⟨zs, hperm, hz⟩ := hy.subperm.trans perm.symm.subperm
    rw [← hv, ← hs, ← hperm.sum_eq]
    exact prefix_exchange ord hz (by rw [hperm.length_eq, hl]; exact hw)
  · obtain ⟨ys, hperm, hy⟩ := (List.take_sublist S (ranked ls)).subperm.trans perm.subperm
    obtain ⟨ps, hp, hw, hv⟩ := realize ls ho hy
    rw [← hperm.sum_eq]
    exact hv.trans (mckp_sound hp (by rw [hw, hperm.length_eq, List.length_take]; exact min_le_left ..))


/-- One hot layer with c available increments and S single-increment cold layers. -/
def localized (S c a b : ℕ) : List LayerMenu :=
  (List.replicate c a :: List.replicate S [b]).map prefixMenu

private theorem localized_value {a b c : ℕ} (hc : c ≤ S) (hb : b ≤ a) :
    mckpDP (localized S c a b) S = c * a + (S - c) * b := by
  have hf : (List.replicate S [b]).flatten = List.replicate S b := by
    clear hc
    induction S with
    | zero => rfl
    | succ n ih => simp [List.replicate_succ, ih]
  have hp : (List.replicate c a ++ List.replicate S b).Pairwise (· ≥ ·) := by
    rw [List.pairwise_append]
    refine ⟨List.pairwise_replicate.mpr (.inr le_rfl), List.pairwise_replicate.mpr
      (.inr le_rfl), ?_⟩
    intro x hx y hy
    rw [(List.mem_replicate.mp hx).2, (List.mem_replicate.mp hy).2]
    exact hb
  unfold localized
  rw [concave_greedy, ranked, List.flatten_cons, hf, List.mergeSort_eq_self (· ≥ ·) hp]
  · simp [List.take_append, List.take_replicate, min_eq_right hc,
      List.sum_replicate]
  · intro t ht
    rcases List.mem_cons.mp ht with rfl | ht
    · exact List.pairwise_replicate.mpr (.inr le_rfl)
    · rw [(List.mem_replicate.mp ht).2]
      simp

/-- Capping the hot layer strictly loses the exact displaced marginal spread. -/
theorem cap_regret {a b c : ℕ} (hc : c < S) (hb : b < a) :
    mckpDP (localized S S a b) S =
      mckpDP (localized S c a b) S + (S - c) * (a - b) ∧
    0 < (S - c) * (a - b) := by
  refine ⟨?_, Nat.mul_pos (Nat.sub_pos_of_lt hc) (Nat.sub_pos_of_lt hb)⟩
  rw [localized_value le_rfl hb.le, localized_value hc.le hb.le, Nat.sub_self, zero_mul,
    add_zero, add_assoc, ← Nat.left_distrib, Nat.add_sub_of_le hb.le,
    ← Nat.right_distrib, Nat.add_sub_of_le hc.le]

end Concave

/-- Each option is one indivisible transaction with integral resource charges. -/
structure Plan where
  /-- Transfer slots. -/
  slots : ℕ
  /-- Exposed interference in scheduler ticks. -/
  exposure : ℕ
  /-- Projected net service gain. -/
  gain : ℕ

/-- Menus with an explicit zero-cost, zero-value alternative in each layer. -/
def Ready (menus : List (List Plan)) : Prop := ∀ m ∈ menus, (⟨0, 0, 0⟩ : Plan) ∈ m

/-- Exact two-resource array DP on the integer grid. -/
def waveDP (menus : List (List Plan)) (S I : ℕ) : ℕ :=
  readCell (rows Plan.slots Plan.exposure Plan.gain S I menus) S I

variable {menus : List (List Plan)} {x y : List Plan} {I J : ℕ}

/-- Every selection within both caps is bounded by the 2D optimum. -/
theorem wave_sound (hx : Valid menus x) (hs : total Plan.slots x ≤ S)
    (hi : total Plan.exposure x ≤ I) : total Plan.gain x ≤ waveDP menus S I :=
  upper _ _ _ _ _ hx le_rfl le_rfl hs hi

/-- The two-resource optimum can be implemented with one plan per layer. -/
theorem wave_attained (h : Ready menus) (S I : ℕ) :
    ∃ x, Valid menus x ∧ total Plan.slots x ≤ S ∧ total Plan.exposure x ≤ I ∧
      total Plan.gain x = waveDP menus S I :=
  attain Plan.slots Plan.exposure Plan.gain S I ⟨0,0,0⟩ rfl rfl menus h le_rfl le_rfl

/-- Increasing either resource cannot lower the optimum. -/
theorem wave_mono (h : Ready menus) (hs : S ≤ T) (hi : I ≤ J) :
    waveDP menus S I ≤ waveDP menus T J := by
  obtain ⟨z, hz, hw, he, hv⟩ := wave_attained h S I
  exact hv.symm.le.trans (wave_sound hz (hw.trans hs) (he.trans hi))

/-- A hard exposure limit can force the optimal scheduler to change plans. -/
theorem interference_switch :
    let m : List (List Plan) := [[⟨0,0,0⟩, ⟨1,4,8⟩, ⟨1,1,6⟩]]
    waveDP m 1 4 = 8 ∧ waveDP m 1 1 = 6 := by
  decide

noncomputable section Pricing

/-- Net return after both resource charges, allowing negative adjusted returns. -/
def reduced (a b : ℝ) (p : Plan) : ℝ :=
  p.gain - a * p.slots - b * p.exposure

/-- Independent per-layer maximization at two resource prices. -/
def Priced (menus : List (List Plan)) (x : List Plan) (a b : ℝ) : Prop :=
  List.Forall₂ (fun m p => p ∈ m ∧ ∀ q ∈ m, reduced a b q ≤ reduced a b p) menus x

/-- Sum of the separate menu maxima plus the two resource endowments. -/
def lagrangianDual (menus : List (List Plan)) (S I : ℕ) (a b : ℝ) : ℝ :=
  a * S + b * I + total (fun m => best m (reduced a b)) menus

variable {a b : ℝ}

/-- Finiteness and no-ops guarantee a per-layer maximizer for every price pair. -/
theorem priced_exists (h : Ready menus) (a b : ℝ) : ∃ z, Priced menus z a b := by
  induction menus with
  | nil => exact ⟨[], .nil⟩
  | cons m ms ih =>
    obtain ⟨p, hp, _, hu⟩ := best_spec (List.ne_nil_of_mem (h m (by simp))) (reduced a b)
    obtain ⟨ps, ht⟩ := ih (fun t ht => h t (by simp [ht]))
    exact ⟨p :: ps, .cons ⟨hp, hu⟩ ht⟩

/-- Expanding the prices commutes with summing across the wave. -/
theorem reduced_sum (x : List Plan) (a b : ℝ) :
    total (reduced a b) x =
      (↑(total Plan.gain x) : ℝ) - a * ↑(total Plan.slots x) - b * ↑(total Plan.exposure x) := by
  induction x with
  | nil => simp [total]
  | cons p ps ih =>
    simp only [total, List.map_cons, List.sum_cons, Nat.cast_add] at ih ⊢
    rw [ih, reduced]
    ring

private theorem price_upper (hx : Valid menus x) (a b : ℝ) :
    total (reduced a b) x ≤ total (fun m => best m (reduced a b)) menus := by
  induction hx with
  | nil => exact le_rfl
  | cons hp _ ih => exact add_le_add (le_best hp _) ih

private theorem price_eq (hx : Priced menus x a b) :
    total (reduced a b) x = total (fun m => best m (reduced a b)) menus := by
  induction hx with
  | nil => rfl
  | @cons m p ms ps hp _ ih =>
    obtain ⟨q, hq, hv, _⟩ := best_spec (List.ne_nil_of_mem hp.1) (reduced a b)
    have he := le_antisymm (le_best hp.1 (reduced a b)) (hv ▸ hp.2 q hq)
    exact congrArg₂ (· + ·) he ih

/-- Weak duality applies to every feasible integer wave at all nonnegative prices. -/
theorem weak_duality (ha : 0 ≤ a) (hb : 0 ≤ b) (hx : Valid menus x)
    (hs : total Plan.slots x ≤ S) (hi : total Plan.exposure x ≤ I) :
    (↑(total Plan.gain x) : ℝ) ≤ lagrangianDual menus S I a b := by
  have hu := price_upper hx a b
  rw [reduced_sum] at hu
  unfold lagrangianDual
  linarith [mul_le_mul_of_nonneg_left (Nat.cast_le.mpr hs) ha,
    mul_le_mul_of_nonneg_left (Nat.cast_le.mpr hi) hb]

/-- In particular, the executable optimum never exceeds the price certificate. -/
theorem wave_dual_bound (h : Ready menus) (S I : ℕ) (ha : 0 ≤ a) (hb : 0 ≤ b) :
    (waveDP menus S I : ℝ) ≤ lagrangianDual menus S I a b := by
  obtain ⟨z, hz, hw, he, hv⟩ := wave_attained h S I
  rw [← hv]
  exact weak_duality ha hb hz hw he

/-- For a maximizer the entire difference is priced slack, even off budget. -/
theorem dual_identity (hx : Priced menus x a b) (S I : ℕ) :
    lagrangianDual menus S I a b = (↑(total Plan.gain x) : ℝ) +
      a * (S - (↑(total Plan.slots x) : ℝ)) + b * (I - (↑(total Plan.exposure x) : ℝ)) := by
  rw [lagrangianDual, ← price_eq hx, reduced_sum]
  ring

/-- Feasibility and complementary slackness certify equality with both optima. -/
theorem complementary_slackness (h : Ready menus) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hx : Priced menus x a b) (hs : total Plan.slots x ≤ S) (hi : total Plan.exposure x ≤ I)
    (hs' : a * (S - (↑(total Plan.slots x) : ℝ)) = 0)
    (hi' : b * (I - (↑(total Plan.exposure x) : ℝ)) = 0) :
    (↑(total Plan.gain x) : ℝ) = lagrangianDual menus S I a b ∧
      total Plan.gain x = waveDP menus S I := by
  have he : lagrangianDual menus S I a b = (↑(total Plan.gain x) : ℝ) := by
    rw [dual_identity hx, hs', hi', add_zero, add_zero]
  refine ⟨he.symm, le_antisymm (wave_sound (hx.imp (fun _ _ hq => hq.1)) hs hi) ?_⟩
  exact Nat.cast_le (α := ℝ) |>.mp ((wave_dual_bound h S I ha hb).trans_eq he)

/-- Everett's conclusion needs no convexity and no no-op assumption.
Every competitor using at most the realized resources has at most this value. -/
theorem everett (ha : 0 ≤ a) (hb : 0 ≤ b) (hx : Priced menus x a b) (hy : Valid menus y)
    (hs : total Plan.slots y ≤ total Plan.slots x)
    (hi : total Plan.exposure y ≤ total Plan.exposure x) :
    total Plan.gain y ≤ total Plan.gain x := by
  have hu := weak_duality ha hb hy hs hi
  rw [dual_identity hx, sub_self, sub_self, mul_zero, mul_zero, add_zero, add_zero] at hu
  exact Nat.cast_le.mp hu

end Pricing

/-- A two-slot jump at a one-slot budget has a strict dual gap for every price. -/
theorem integer_gap (a b : ℝ) :
    let m : List (List Plan) := [[⟨0,0,0⟩, ⟨2,0,2⟩]]
    waveDP m 1 0 = 0 ∧ 1 ≤ lagrangianDual m 1 0 a b := by
  let ps : List Plan := [⟨0,0,0⟩, ⟨2,0,2⟩]
  have h₀ := le_best (show (⟨0,0,0⟩ : Plan) ∈ ps by simp [ps]) (reduced a b)
  have h₂ := le_best (show (⟨2,0,2⟩ : Plan) ∈ ps by simp [ps]) (reduced a b)
  refine ⟨by decide, ?_⟩
  change 1 ≤ lagrangianDual [ps] 1 0 a b
  simp [lagrangianDual, total, reduced] at h₀ h₂ ⊢
  linarith

/-- Pointwise exposure protection, also applicable to a certified p99 envelope. -/
theorem tail_protection {base wave : ℕ} (h : wave ≤ base + total Plan.exposure x)
    (hi : total Plan.exposure x ≤ I) : wave ≤ base + I :=
  h.trans (Nat.add_le_add_left hi _)

private theorem exceedances {base wave : List ℕ} (q : ℕ)
    (h : List.Forall₂ (fun t u => u ≤ t + I) base wave) :
    (wave.filter fun u => decide (q + I < u)).length ≤
      (base.filter fun t => decide (q < t)).length := by
  induction h with
  | nil => exact le_rfl
  | cons h _ ih =>
    simp only [List.filter_cons, decide_eq_true_eq]
    split <;> split <;> first | omega | simp only [List.length_cons]; omega

/-- A baseline empirical p99 threshold plus the cap covers at least 99 percent
of the same token observations, without independence assumptions. -/
theorem p99_protection {base wave : List ℕ} {q : ℕ}
    (h : List.Forall₂ (fun t u => ∃ z, u ≤ t + total Plan.exposure z ∧
      total Plan.exposure z ≤ I) base wave)
    (hq : 100 * (base.filter fun t => decide (q < t)).length ≤ base.length) :
    100 * (wave.filter fun u => decide (q + I < u)).length ≤ wave.length := by
  have he := exceedances (I := I) q (h.imp (by
    rintro _ _ ⟨z, hu, hz⟩
    exact tail_protection hu hz))
  rw [← h.length_eq]
  exact (Nat.mul_le_mul_left _ he).trans hq

/-- Even with no-ops, one occupied slot can exceed any proposed exposure bound. -/
theorem slots_unbounded (I : ℕ) :
    ∃ m z, Ready m ∧ Valid m z ∧ total Plan.slots z = 1 ∧ I < total Plan.exposure z ∧
      ∀ y, Valid m y → total Plan.gain y ≤ total Plan.gain z := by
  let p : Plan := ⟨1,I+1,1⟩
  refine ⟨[[⟨0,0,0⟩, p]], [p], by simp [Ready], .cons (by simp) .nil, rfl,
    by simp [total, p], ?_⟩
  intro y hy
  cases hy with
  | cons hp ht =>
    cases ht
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl <;> simp [total, p]

end MLResearch.RebalancerMultiLayerKnapsackWaveScheduler
