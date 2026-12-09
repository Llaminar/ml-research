/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.MoEPrefetchAndExactSuperaccumulators
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.Convex.Jensen

/-! # Temporal expert unions, two-tier residency, ordered replay and bookend sensitivity -/

namespace MLResearch.QFNMoEHotSetCachingAndBookendSchedule

open Finset
open scoped RealInnerProductSpace
open MoEPrefetchAndExactSuperaccumulators (expectedOccupancy isTopK static_cache_exchange
  roundBinary32)

variable {E : ℕ}

/-- Inclusive prefix of routed expert sets, with token zero already present. -/
def seen (route : ℕ → Finset ℕ) : ℕ → Finset ℕ
  | 0 => route 0
  | n + 1 => seen route n ∪ route (n + 1)

/-- Jaccard similarity of two expert sets, with rational division. -/
def jaccard (a b : Finset ℕ) : ℚ := (a ∩ b).card / ((a ∪ b).card : ℚ)

/-- Each expert is charged on the unique transition at which it first appears. -/
theorem union_telescope (e : ℕ → Finset ℕ) (n : ℕ) :
    (seen e n).card = (e 0).card + ∑ t ∈ range n, (e (t+1) \ seen e t).card := by
  induction n with
  | zero => simp [seen]
  | succ n ih =>
    rw [seen, sum_range_succ, ← Nat.add_assoc, ← ih]
    have h := card_sdiff_add_card_inter (e (n+1)) (seen e n)
    rw [inter_comm] at h
    have := card_union_add_card_inter (seen e n) (e (n+1))
    omega

/-- Marginal weight fetches decrease when more prior experts are resident. -/
theorem diminishing_marginal (a b next : Finset ℕ) (h : a ⊆ b) :
    (next \ b).card ≤ (next \ a).card :=
  card_le_card fun _ hi => mem_sdiff.mpr ⟨(mem_sdiff.mp hi).1, fun hj => (mem_sdiff.mp hi).2 (h hj)⟩

/-- For equal nonempty route widths, the pair similarity determines the exact new count. -/
theorem jaccard_novelty (a b : Finset ℕ) (k : ℕ) (hk : 0 < k)
    (ha : a.card = k) (hb : b.card = k) :
    ((b \ a).card : ℚ) = k * (1 - jaccard a b) / (1 + jaccard a b) := by
  have hu : 0 < (a ∪ b).card := (ha ▸ hk : 0 < a.card) |>.trans_le
    (card_le_card (subset_union_left : a ⊆ a ∪ b))
  have h₁ := card_union_add_card_inter a b
  have h₂ := card_sdiff_add_card_inter b a
  rw [inter_comm b a] at h₂
  rw [ha, hb] at h₁
  rw [hb] at h₂
  have h₃ : ((a ∪ b).card : ℚ) + (a ∩ b).card = k + (k : ℚ) := by exact_mod_cast h₁
  have h₄ : ((b \ a).card : ℚ) + (a ∩ b).card = k := by exact_mod_cast h₂
  have hp : (0 : ℚ) < (a ∪ b).card := by exact_mod_cast hu
  unfold jaccard
  apply (eq_div_iff (by positivity)).2
  field_simp
  nlinarith [congrArg (fun z : ℚ => z * (b \ a).card) h₃,
    congrArg (fun z : ℚ => z * (k : ℚ)) h₄]

/-- Summing consecutive novelty upper-bounds the union even with long-distance repetitions. -/
theorem jaccard_chain (e : ℕ → Finset ℕ) (n k : ℕ) (hk : 0 < k) (width : ∀ t, (e t).card = k) :
    ((seen e n).card : ℚ) ≤ k + ∑ t ∈ range n,
      k * (1 - jaccard (e t) (e (t+1))) / (1 + jaccard (e t) (e (t+1))) := by
  rw [union_telescope, Nat.cast_add, Nat.cast_sum, width]
  apply add_le_add_right
  apply sum_le_sum
  intro t _
  rw [← jaccard_novelty _ _ k hk (width t) (width (t+1))]
  have h : e t ⊆ seen e t := by cases t <;> simp [seen]
  exact_mod_cast diminishing_marginal _ _ _ h

/-- Independent-token occupancy is maximized at uniform inclusion marginals. For two or more
tokens Jensen is strict exactly when some two marginals differ. More generally, any doubly
stochastic mixing of the inclusion marginals increases occupancy weakly (Schur concavity). -/
theorem uniform_occupancy (p : Fin E → ℝ) (m : ℕ) (hm : 2 ≤ m) (hE : 0 < E)
    (hp : ∀ i, p i ∈ Set.Icc 0 1) :
    let avg := (∑ i, p i) / E
    let bound := (E : ℝ) * (1 - (1 - avg)^m)
    expectedOccupancy p m ≤ bound ∧ (expectedOccupancy p m < bound ↔ ∃ i j, p i ≠ p j) ∧
    ∀ a : Fin E → Fin E → ℝ, (∀ i j, 0 ≤ a i j) → (∀ i, ∑ j, a i j = 1) →
      (∀ j, ∑ i, a i j = 1) → expectedOccupancy p m ≤
        expectedOccupancy (fun i => ∑ j, a i j * p j) m := by
  dsimp only
  have pos : (0 : ℝ) < E := by exact_mod_cast hE
  have cv : StrictConvexOn ℝ (Set.Ici 0) (fun z : ℝ => z^m) := by
    simpa only [Real.rpow_natCast] using
      (strictConvexOn_rpow (p := (m : ℝ)) (by exact_mod_cast (show 1 < m by omega)))
  let w := (E : ℝ)⁻¹
  have hw : ∀ i ∈ (univ : Finset (Fin E)), 0 < w := fun _ _ => inv_pos.mpr pos
  have hw₁ : ∑ _i : Fin E, w = 1 := by simp [w, pos.ne']
  have hmem : ∀ i ∈ univ, 1 - p i ∈ Set.Ici (0 : ℝ) := fun i _ => sub_nonneg.mpr (hp i).2
  have avg : (∑ i, w • (1 - p i)) = 1 - (∑ i, p i) / E := by
    simp [w, smul_eq_mul, ← mul_sum, sum_sub_distrib, mul_sub, div_eq_inv_mul, pos.ne']
  have weak := cv.convexOn.map_sum_le (fun i hi => (hw i hi).le) hw₁ hmem
  have strict := cv.map_sum_lt_iff_of_pos hw hw₁ hmem
  rw [avg] at weak strict
  simp only [smul_eq_mul, ← mul_sum, mem_univ, true_and, ne_eq, sub_right_inj] at weak strict
  have cancel (z : ℝ) : (E : ℝ) * (w * z) = z := by simp [w, pos.ne']
  have occupancy (q : Fin E → ℝ) : expectedOccupancy q m = E - ∑ i, (1 - q i)^m := by
    simp [expectedOccupancy, sum_sub_distrib]
  rw [occupancy]
  simp only [mul_sub, mul_one]
  refine ⟨?_, ?_, ?_⟩
  · linarith [mul_le_mul_of_nonneg_left weak pos.le, cancel (∑ i, (1 - p i)^m)]
  · rw [← mul_lt_mul_iff_right₀ pos, cancel] at strict
    rw [← strict]
    constructor <;> intro h <;> linarith
  · intro a nonneg row col
    rw [occupancy]
    apply sub_le_sub_left
    have hj (i : Fin E) := cv.convexOn.map_sum_le (fun j (_ : j ∈ univ) => nonneg i j) (row i) hmem
    simp only [smul_eq_mul, mul_sub, mul_one, sum_sub_distrib, row] at hj
    calc
      _ ≤ ∑ i, ∑ j, a i j * (1 - p j)^m := sum_le_sum fun i _ => hj i
      _ = ∑ j, (1 - p j)^m := by rw [sum_comm]; simp [← sum_mul, col]

/-- The token-first work list has one fetch per slot. Traversing its distinct expert keys
once, in sorted order, gives exactly the union denominator for the new read count. -/
theorem weight_reuse (slots : ℕ → List ℕ) (n k : ℕ) (h : ∀ t, (slots t).length = k) :
    let work := (List.range (n+1)).flatMap slots
    let groups := work.toFinset.sort (· ≤ ·)
    (work.length : ℚ) / groups.length = k * ((n : ℚ)+1) / (seen (fun t => (slots t).toFinset) n).card := by
  let trace (m : ℕ) := (List.range m).flatMap slots
  have count (m : ℕ) : (trace m).length = m*k := by
    simp [trace, h, List.length_flatMap]
  have keys (m : ℕ) : (trace (m+1)).toFinset = seen (fun t => (slots t).toFinset) m := by
    induction m with
    | zero => simp [trace, List.range_succ, seen]
    | succ m ih =>
      change ((List.range ((m+1)+1)).flatMap slots).toFinset = _
      rw [List.range_succ]
      simpa [seen, trace] using congrArg (· ∪ (slots (m+1)).toFinset) ih
  change ((trace (n+1)).length : ℚ) / ((trace (n+1)).toFinset.sort (· ≤ ·)).length = _
  simp [length_sort, keys, count, mul_comm]

/-- Exact decode reuse at 8, 16 and 63 tokens from integer window totals over 48 layers. -/
theorem decode_union_witnesses :
    (80 / (107981 / 2688) : ℚ) = 215040/107981 ∧
    (160 / (4129 / 64) : ℚ) = 10240/4129 ∧ (630 / (6185 / 48) : ℚ) = 6048/1237 := by norm_num

/-- A capacity-C set maximizes hit mass exactly when no single resident-for-cold exchange
improves it. Ties allow multiple optimal sets. -/
theorem top_residency (p : Fin E → ℝ) (s : Finset (Fin E)) (c : ℕ) :
    isTopK p c s ↔ s.card = c ∧ ∀ t : Finset (Fin E), t.card = c → ∑ j ∈ t, p j ≤ ∑ i ∈ s, p i := by
  constructor
  · intro hs
    refine ⟨hs.1, fun t ht => static_cache_exchange p s t (hs.1.trans ht.symm) ?_⟩
    exact fun i hi j hj => hs.2 i (mem_sdiff.mp hi).1 j (mem_sdiff.mp hj).2
  · rintro ⟨hc, optimum⟩
    refine ⟨hc, ?_⟩
    intro i hi j hj
    have fresh : j ∉ s.erase i := fun h => hj (mem_of_mem_erase h)
    have size : (insert j (s.erase i)).card = c := by
      rw [card_insert_of_notMem fresh, card_erase_add_one hi, hc]
    have swap := optimum _ size
    rw [sum_insert fresh] at swap
    linarith [add_sum_erase _ p hi]

/-- Serial service at hot and cold dispatch prices. -/
def service {F : Type*} [Ring F] (hit gpu cpu : F) : F := gpu + (1-hit)*(cpu-gpu)

/-- A normalized dispatch histogram reduces the expectation to the resident hit mass. -/
theorem dispatch_expectation (p : Fin E → ℝ) (s : Finset (Fin E)) (gpu cpu : ℝ)
    (h : ∑ i, p i = 1) :
    (∑ i ∈ s, p i * gpu) + (∑ i ∈ univ \ s, p i * cpu) = service (∑ i ∈ s, p i) gpu cpu := by
  have part := sum_sdiff (subset_univ s) (f := p)
  rw [h] at part
  rw [← sum_mul, ← sum_mul, service]
  linear_combination cpu * part

/-- Each grouped window pays once per distinct nonresident expert. Averaging arbitrary
weighted windows gives the same decomposition without token or expert independence. -/
theorem window_miss_latency (s : Finset ℕ) (gpu cpu : ℚ) :
    let cost (u : Finset ℕ) := (u ∩ s).card * gpu + (u \ s).card * cpu
    (∀ u, cost u = u.card * gpu + (u \ s).card * (cpu-gpu)) ∧
    ∀ (n : ℕ) (windows : Fin n → Finset ℕ) (w : Fin n → ℚ),
      ∑ i, w i * cost (windows i) = (∑ i, w i * (windows i).card) * gpu +
        (∑ i, w i * (windows i \ s).card) * (cpu-gpu) := by
  intro cost
  have splitCost (u : Finset ℕ) : cost u = u.card * gpu + (u \ s).card * (cpu-gpu) := by
    have hc : ((u \ s).card : ℚ) + (u ∩ s).card = u.card := by
      exact_mod_cast card_sdiff_add_card_inter u s
    dsimp [cost]
    linear_combination gpu * hc
  refine ⟨splitCost, ?_⟩
  intro n windows w
  simp only [splitCost, mul_add, ← mul_assoc, sum_add_distrib, sum_mul]

/-- Exact speedups relative to all-cold execution and uniform capacity-C placement. -/
theorem tier_speedups (h gpu cpu c e : ℚ) :
    service 0 gpu cpu / service h gpu cpu = cpu / (cpu - h*(cpu-gpu)) ∧
    service (c/e) gpu cpu / service h gpu cpu =
      (cpu - c/e*(cpu-gpu)) / (cpu - h*(cpu-gpu)) := by
  unfold service
  constructor <;> congr 1 <;> ring

/-- Piecewise-linear rank-mass scenario through the measured decode top-10 and top-50 anchors. -/
theorem decode_placement_witnesses :
    let h₁₀ : ℚ := 1261/3780
    let h₅₀ : ℚ := 4661/6048
    let speed (c h : ℚ) := (4 / service h 1 4, service (c/512) 1 4 / service h 1 4)
    speed 32 (h₁₀ + (22/40)*(h₅₀-h₁₀)) = (806400/459253, 768600/459253) ∧
    speed 50 h₅₀ = (8064/3403, 59787/27224) ∧
    speed 64 (h₅₀ + (14/161)*(1-h₅₀)) = (8832/3595, 8004/3595) := by
  norm_num [service]

/-- A placement cannot serve any dispatch after a disjoint support shift. -/
theorem phase_shift_static (s support : Finset ℕ) (h : Disjoint s support) (p : ℕ → ℚ)
    (hp : ∀ i ∉ support, p i = 0) : ∑ i ∈ s, p i = 0 :=
  sum_eq_zero fun i hi => hp i (fun hj => Finset.disjoint_left.mp h hi hj)

/-- Distinct IDs more recent than the latest access to x, in a newest-first history. -/
def newer (x : ℕ) : List ℕ → Finset ℕ
  | [] => ∅
  | y :: ys => if x = y then ∅ else insert y (newer x ys)

/-- LRU misses from the stack-distance criterion, including compulsory misses. -/
def lruMisses (c : ℕ) : List ℕ → List ℕ → ℕ
  | [], _ => 0
  | x :: xs, hist =>
    (if x ∈ hist ∧ (newer x hist).card < c then 0 else 1) + lruMisses c xs (x :: hist)

private theorem newer_subset (x : ℕ) (s : Finset ℕ) (past old : List ℕ)
    (hx : x ∈ past) (hs : past.toFinset ⊆ s) : newer x (past ++ old) ⊆ s.erase x := by
  induction past with
  | nil => simp at hx
  | cons y ys ih =>
    by_cases he : x = y
    · simp [newer, he]
    · have hy : y ∈ s := hs (by simp)
      have ht : ys.toFinset ⊆ s := fun i hi => hs (by simp [List.mem_toFinset.mp hi])
      simp only [List.cons_append, newer, ite_eq_right he]
      exact insert_subset (mem_erase.mpr ⟨Ne.symm he, hy⟩)
        (ih (by simpa [he] using hx) ht)

private theorem lru_budget (c : ℕ) (s : Finset ℕ) (cap : s.card ≤ c) (xs past old : List ℕ)
    (hs : xs.toFinset ⊆ s) (hp : past.toFinset ⊆ s) :
    lruMisses c xs (past ++ old) + past.toFinset.card ≤ s.card := by
  induction xs generalizing past with
  | nil => simpa [lruMisses] using card_le_card hp
  | cons x xs ih =>
    have hx : x ∈ s := hs (by simp)
    have ht : xs.toFinset ⊆ s := fun i hi => hs (by simp [List.mem_toFinset.mp hi])
    have step := ih (x :: past) ht (by simpa using insert_subset hx hp)
    simp only [List.cons_append, List.toFinset_cons] at step
    rw [lruMisses]
    by_cases held : x ∈ past
    · have dist := (card_le_card (newer_subset x s past old held hp)).trans_lt (card_erase_lt_of_mem hx)
      simp [List.mem_append, held, dist.trans_le cap] at step ⊢
      exact step
    · rw [card_insert_of_notMem (by simpa using held)] at step
      split <;> omega

/-- With arbitrary initial recency history, a stable support of size at most C costs at most
one miss per distinct ID over the entire phase, however long it runs. -/
theorem lru_phase_recovery (xs old : List ℕ) (c : ℕ) (h : xs.toFinset.card ≤ c) :
    lruMisses c xs old ≤ xs.toFinset.card ∧ lruMisses c xs old ≤ c := by
  have bound := lru_budget c xs.toFinset h xs [] old (Subset.rfl) (by simp)
  simp only [List.nil_append, List.toFinset_nil, card_empty, Nat.add_zero] at bound
  exact ⟨bound, bound.trans h⟩

/-- A work item owns one token and route-slot address. The evaluator includes weight
multiplication and returns the same arithmetic result for a given address in either traversal. -/
def scatter {A V : Type*} [DecidableEq A] (eval : A → V) (base : A → V)
    (jobs : List A) : A → V :=
  jobs.foldl (fun buf a => Function.update buf a (eval a)) base

/-- A completed scatter overwrites exactly the visited addresses. -/
theorem scatter_lookup {A V : Type*} [DecidableEq A] (eval base : A → V) (jobs : List A) (a : A) :
    scatter eval base jobs a = if a ∈ jobs then eval a else base a := by
  induction jobs generalizing base with
  | nil => simp [scatter]
  | cons b bs ih =>
    change scatter eval (Function.update base b (eval b)) bs a = _
    rw [ih]
    by_cases hab : a = b <;> by_cases h : a ∈ bs <;> simp [hab, h, Function.update]

/-- A permutation of work-item addresses leaves the entire scattered buffer identical. -/
theorem scatter_perm {A V : Type*} [DecidableEq A] (eval base : A → V) {xs ys : List A}
    (h : xs.Perm ys) : scatter eval base xs = scatter eval base ys := by
  funext a
  simp only [scatter_lookup, h.mem_iff]

/-- Sorting by expert ID and replaying the token's slots in order preserves every output bit
for an arbitrary deterministic word-valued step, including nonassociative FP32 addition. -/
theorem expert_first_replay {V : Type*} (jobs : List (ℕ × ℕ)) (expert : ℕ × ℕ → ℕ)
    (eval base : ℕ × ℕ → V) (token k : ℕ) (complete : ∀ j < k, (token,j) ∈ jobs)
    (step : BitVec 32 → V → BitVec 32) (init : BitVec 32) :
    let buf := scatter eval base (jobs.mergeSort (fun a b => decide (expert a ≤ expert b)))
    ((List.range k).map (fun j => buf (token,j))).foldl step init =
      ((List.range k).map (fun j => eval (token,j))).foldl step init := by
  dsimp only
  rw [scatter_perm eval base (List.mergeSort_perm jobs _)]
  congr 1
  apply List.map_congr_left
  intro j hj
  simp [scatter_lookup, complete j (List.mem_range.mp hj)]

/-- Changing cross-slot accumulation order changes a binary32 result even for integral inputs. -/
theorem slot_order_obstruction :
    let h : ℚ := 2^24
    roundBinary32 (roundBinary32 (h + 1) - h) = 0 ∧
      roundBinary32 (roundBinary32 (h - h) + 1) = 1 := by decide +kernel

/-- In a bandwidth-limited window, increasing reuse strictly reduces the fetch component
at fixed positive dispatch count and fixed positive cost per distinct expert. -/
theorem reuse_compresses_baseline (fixed work cost lo hi : ℚ)
    (hw : 0 < work) (hc : 0 < cost) (hl : 0 < lo) (h : lo < hi) :
    fixed + work*cost/hi < fixed + work*cost/lo := by
  exact add_lt_add_right (div_lt_div_of_pos_left (mul_pos hw hc) hl h) fixed

/-- Removing the same cost per distinct fetch saves exactly in proportion to the union sizes,
even when a fixed transaction cost survives both kernels. -/
theorem proportional_savings (fixed price cut realU uniformU : ℚ)
    (hc : 0 < cut) (hu : 0 < uniformU) :
    let gain u := (fixed+u*price) - (fixed+u*(price-cut))
    gain realU / gain uniformU = realU/uniformU := by
  dsimp only
  have g (u : ℚ) : fixed+u*price - (fixed+u*(price-cut)) = u*cut := by ring
  rw [g, g]
  field_simp

/-- At the two recorded baselines, a common fractional saving gives a 79/102 gain ratio. -/
theorem hardware_compression_witness (fraction : ℚ) (h : 0 < fraction) :
    (158*fraction)/(204*fraction) = 79/102 ∧ 158*fraction < 204*fraction := by
  constructor
  · field_simp
    ring
  · linarith

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- The normalized output energy has the cosine cross term. Its two self-energy terms
are ordered exactly by the squared shared/routed norm ratio. -/
theorem mixture_energy (s r : V) (hr : 0 < ‖r‖) (ratio cosθ : ℝ)
    (hs : ‖s‖ = ratio * ‖r‖) (hc : ⟪s,r⟫ = cosθ * ‖s‖ * ‖r‖) :
    (‖s+r‖ / ‖r‖)^2 = 1 + ratio^2 + 2*ratio*cosθ ∧
    (‖r‖^2 < ‖s‖^2 ↔ 1 < ratio) := by
  constructor
  · rw [div_pow, norm_add_sq_real, hc, hs]
    field_simp
    ring
  · rw [sq_lt_sq₀ (norm_nonneg _) (norm_nonneg _), hs]
    simpa using (mul_lt_mul_iff_left₀ (a := ‖r‖) hr (b := 1) (c := ratio))

/-- If negative alignment is bounded by rho, the combined norm retains at least
a fraction 1-rho of the routed norm. -/
theorem mixture_norm_floor (s r : V) (rho : ℝ) (h₀ : 0 ≤ rho) (h₁ : rho ≤ 1)
    (hc : -(rho*‖s‖*‖r‖) ≤ ⟪s,r⟫) : (1-rho)*‖r‖ ≤ ‖s+r‖ := by
  have eng := norm_add_sq_real s r
  have lower : ((1-rho)*‖r‖)^2 ≤ ‖s+r‖^2 := by
    nlinarith [mul_nonneg h₀ (sq_nonneg (‖s‖-‖r‖)),
      mul_nonneg (sub_nonneg.mpr h₁) (sq_nonneg ‖s‖),
      mul_nonneg (mul_nonneg h₀ (sub_nonneg.mpr h₁)) (sq_nonneg ‖r‖)]
  exact (sq_le_sq₀ (mul_nonneg (sub_nonneg.mpr h₁) (norm_nonneg r)) (norm_nonneg _)).mp lower

/-- A relative shared perturbation has output error bounded by eps times ratio/(1-rho).
The same denominator bounds an equal fractional perturbation on the routed branch. -/
theorem branch_error_caps (s r ds dr : V) (eps rho ratio : ℝ) (hr : 0 < ‖r‖)
    (h₀ : 0 ≤ rho) (h₁ : rho < 1) (he : 0 ≤ eps) (hs : ‖s‖ = ratio*‖r‖)
    (hc : -(rho*‖s‖*‖r‖) ≤ ⟪s,r⟫) (es : ‖ds‖ ≤ eps*‖s‖) (er : ‖dr‖ ≤ eps*‖r‖) :
    ‖ds‖/‖s+r‖ ≤ eps*ratio/(1-rho) ∧ ‖dr‖/‖s+r‖ ≤ eps/(1-rho) := by
  have pos := sub_pos.mpr h₁
  have hf := mixture_norm_floor s r rho h₀ h₁.le hc
  have total := (mul_pos pos hr).trans_le hf
  have ratio₀ : 0 ≤ ratio := nonneg_of_mul_nonneg_left (hs ▸ norm_nonneg s) hr
  rw [hs, ← mul_assoc] at es
  constructor
  · rw [div_le_div_iff₀ total pos]
    nlinarith only [mul_le_mul_of_nonneg_right es pos.le,
      mul_le_mul_of_nonneg_left hf (mul_nonneg he ratio₀)]
  · rw [div_le_div_iff₀ total pos]
    nlinarith only [mul_le_mul_of_nonneg_right er pos.le, mul_le_mul_of_nonneg_left hf he]

omit [InnerProductSpace ℝ V] in
/-- For equal fractional perturbations the ratio of component condition numbers within
one layer is exactly the norm ratio, including the actual output normalization. -/
theorem component_condition_ratio (s r : V) (hr : 0 < ‖r‖) (ht : 0 < ‖s+r‖) :
    (‖s‖/‖s+r‖) / (‖r‖/‖s+r‖) = ‖s‖/‖r‖ := by field_simp

/-- Bookend-to-body multipliers of the rounded PF ratios and the direction of energy dominance. -/
theorem bookend_coefficients :
    let body : ℚ := 35/100
    let first : ℚ := 172/100
    let last : ℚ := 327/100
    body^2 < 1 ∧ 1 < first^2 ∧ 1 < last^2 ∧ first/body = 172/35 ∧ last/body = 327/35 := by
  norm_num

/-- Dropping a nonnegative scalar gate below threshold incurs this absolute local norm error. -/
theorem gate_skip_cap (g tau : ℝ) (y : V) (hg : 0 ≤ g) (hlt : g < tau) :
    ‖g • y‖ ≤ tau * ‖y‖ := by
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hg]
  exact mul_le_mul_of_nonneg_right hlt.le (norm_nonneg _)

/-- A power-of-two gate below 0.05 survives binary32 multiplication by one. Its exact
normal encoding (biased exponent 122, zero fraction) differs from the skip's positive zero. -/
theorem gate_skip_word_witness :
    (1/32 : ℚ) < 1/20 ∧ roundBinary32 ((1/32 : ℚ)*1) = (2:ℚ)^(-5:ℤ) ∧
    (BitVec.ofNat 32 ((127-5)*2^23)) = 0x3d000000 ∧ (0x3d000000 : BitVec 32) ≠ 0 := by
  decide +kernel

end MLResearch.QFNMoEHotSetCachingAndBookendSchedule
