/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.ContinuousBatchingAndPLEPacking
import MLResearch.MoEPrefetchAndExactSuperaccumulators

/-!
# Disaggregated prefill and decode, layer streaming, and hierarchical expert exchange

GPU service times determine the capacity of the two dedicated pools. Ordered layer releases
and a single work-conserving link determine the handoff makespan. Expert assignments and
queue lengths describe the synchronous barrier and the completion time seen by each request.
-/

namespace MLResearch.DisaggregatedPDAndDeepEP

open Finset

noncomputable section

/-! ## GPU pools and the handoff deadline

The capacity comparison ranges over nonempty integer splits that meet the latency policies
throughout this model. The link consumes `h` units of serialized service per request.
Matching a target rate means sustaining at least that rate.
-/

/-- Request rate supported by both compute pools when prefill receives `g` GPUs. -/
def pdRate (G p d g : ℝ) : ℝ := min (g / p) ((G - g) / d)

private theorem rate_branches {G p d : ℝ} (hp : 0 < p) (hd : 0 < d) (g : ℝ) :
    (g ≤ G * p / (p + d) → pdRate G p d g = g / p) ∧
    (G * p / (p + d) ≤ g → pdRate G p d g = (G - g) / d) := by
  have hs := add_pos hp hd
  constructor
  · intro h
    apply min_eq_left
    rw [div_le_div_iff₀ hp hd]
    linarith [(le_div_iff₀ hs).mp h]
  · intro h
    apply min_eq_right
    rw [div_le_div_iff₀ hd hp]
    linarith [(div_le_iff₀ hs).mp h]

/-- Perfect pooling bounds every real split. Only the branch intersection attains the bound. -/
theorem continuous_pd_optimality {G p d : ℝ} (hp : 0 < p) (hd : 0 < d) (g : ℝ) :
    pdRate G p d g ≤ G / (p + d) ∧
      (pdRate G p d g = G / (p + d) ↔ g = G * p / (p + d)) := by
  have hs := add_pos hp hd
  rcases le_total g (G * p / (p + d)) with h | h
  · rw [(rate_branches hp hd g).1 h, div_le_div_iff₀ hp hs, div_eq_div_iff hp.ne' hs.ne',
      eq_div_iff hs.ne']
    exact ⟨(le_div_iff₀ hs).mp h, Iff.rfl⟩
  · rw [(rate_branches hp hd g).2 h, div_le_div_iff₀ hd hs, div_eq_div_iff hd.ne' hs.ne',
      eq_div_iff hs.ne']
    have := (div_le_iff₀ hs).mp h
    constructor
    · linarith
    · constructor <;> intro he <;> linarith

/-- For a positive cluster, attaining pooled throughput is equivalent to the service-time ratio. -/
theorem balanced_pool_ratio {G p d : ℝ} (hG : 0 < G) (hp : 0 < p) (hd : 0 < d) (g : ℝ) :
    pdRate G p d g = G / (p + d) ↔ g / (G - g) = p / d := by
  rw [(continuous_pd_optimality hp hd g).2, eq_div_iff (add_pos hp hd).ne']
  by_cases h : G - g = 0
  · have hg : g = G := by linarith
    subst g
    simp [(div_pos hp hd).ne, mul_add, (mul_pos hG hd).ne']
  · rw [div_eq_div_iff h hd.ne']
    constructor <;> intro he <;> linarith

/-- Clamp an integer allocation to the legal two-pool interval for a cluster of at least two. -/
def clampSplit (G n : ℕ) : ℕ := max 1 (min (G - 1) n)

/-- Both clamped endpoints are feasible and the better endpoint attains the global integer maximum. -/
theorem integer_split_bracket {G : ℕ} (hG : 2 ≤ G) {p d : ℝ} (hp : 0 < p) (hd : 0 < d) :
    let t := G * p / (p + d)
    let lo := clampSplit G ⌊t⌋₊
    let hi := clampSplit G ⌈t⌉₊
    let rate := fun g : ℕ => pdRate G p d g
    lo ∈ Ico 1 G ∧ hi ∈ Ico 1 G ∧
      IsGreatest (rate '' (Set.Ico 1 G)) (max (rate lo) (rate hi)) := by
  intro t lo hi rate
  have feasible (n : ℕ) : clampSplit G n ∈ Ico 1 G := by
    simp only [clampSplit, mem_Ico, le_max_iff, le_refl, true_or, true_and, max_lt_iff]
    exact ⟨by omega, (min_le_left ..).trans_lt (by omega)⟩
  have hl := feasible ⌊t⌋₊
  have hh := feasible ⌈t⌉₊
  refine ⟨hl, hh, ?_, ?_⟩
  · rcases le_total (rate lo) (rate hi) with h | h
    · exact ⟨hi, mem_Ico.mp hh, (max_eq_right h).symm⟩
    · exact ⟨lo, mem_Ico.mp hl, (max_eq_left h).symm⟩
  · rintro _ ⟨g, ⟨hg, hgG⟩, rfl⟩
    have ht : 0 ≤ t := by dsimp [t]; positivity
    rcases le_total (g : ℝ) t with h | h
    · have hgf := (Nat.le_floor_iff ht).2 h
      have hgl : g ≤ lo := (le_min (by omega) hgf).trans (le_max_right ..)
      have hlf : lo ≤ ⌊t⌋₊ := max_le (hg.trans hgf) (min_le_right ..)
      have hlt := (Nat.le_floor_iff ht).1 hlf
      apply le_trans _ (le_max_left ..)
      dsimp only [rate]
      rw [(rate_branches hp hd _).1 h, (rate_branches hp hd _).1 hlt]
      exact div_le_div_of_nonneg_right (by exact_mod_cast hgl) hp.le
    · have hcg := Nat.ceil_le.2 h
      have hhg : hi ≤ g := max_le hg ((min_le_right ..).trans hcg)
      have hch : ⌈t⌉₊ ≤ hi := (le_min (by omega) le_rfl).trans (le_max_right ..)
      have hth := Nat.ceil_le.1 hch
      apply le_trans _ (le_max_right ..)
      dsimp only [rate]
      rw [(rate_branches hp hd _).2 h, (rate_branches hp hd _).2 hth]
      exact div_le_div_of_nonneg_right (sub_le_sub_left (by exact_mod_cast hhg) _) hd.le

/-- The nearest integer to 7/5 is 1, yet the upper bracket gives strictly higher throughput. -/
theorem nearest_rounding_failure :
    (7 * 1 / (1 + 4) : ℝ) = 7 / 5 ∧ ⌊(7 / 5 + 1 / 2 : ℝ)⌋₊ = 1 ∧
      pdRate 7 1 4 1 = 1 ∧ pdRate 7 1 4 2 = 5 / 4 ∧ pdRate 7 1 4 1 < pdRate 7 1 4 2 := by
  norm_num [pdRate, Nat.floor_eq_iff (by norm_num : (0 : ℝ) ≤ 19 / 10)]

/-- The ceiling test characterizes splits meeting the colocated rate on compute and link. -/
theorem pd_match_iff {r p d : ℝ} (hr : 0 < r) (hp : 0 < p) (hd : 0 < d) (G : ℕ) (h : ℝ) :
    (∃ g ∈ Ico 1 G, r ≤ pdRate G p d g ∧ r * h ≤ 1) ↔
      ⌈r * p⌉₊ + ⌈r * d⌉₊ ≤ G ∧ r * h ≤ 1 := by
  have stage (g : ℕ) : r ≤ pdRate G p d g ↔
      ⌈r * p⌉₊ ≤ g ∧ (g : ℝ) + r * d ≤ G := by
    rw [pdRate, le_min_iff, le_div_iff₀ hp, le_div_iff₀ hd, Nat.ceil_le]
    constructor <;> rintro ⟨h₁, h₂⟩ <;> exact ⟨h₁, by linarith⟩
  constructor
  · rintro ⟨g, hg, hs, hl⟩
    obtain ⟨h₁, h₂⟩ := (stage g).1 hs
    have hgG := (mem_Ico.mp hg).2.le
    have h₃ : ⌈r * d⌉₊ ≤ G - g := Nat.ceil_le.2 (by rw [Nat.cast_sub hgG]; linarith)
    exact ⟨by omega, hl⟩
  · rintro ⟨hs, hl⟩
    have h₁ := Nat.ceil_pos.2 (mul_pos hr hp)
    have h₂ := Nat.ceil_pos.2 (mul_pos hr hd)
    refine ⟨_, mem_Ico.mpr ⟨h₁, by omega⟩, (stage _).2 ⟨le_rfl, ?_⟩, hl⟩
    have bound : (⌈r * p⌉₊ : ℝ) + ⌈r * d⌉₊ ≤ G := by exact_mod_cast hs
    linarith [Nat.le_ceil (r * d)]

/-- Strict improvement needs one GPU above each floor and strict headroom on the link. -/
theorem pd_beat_iff {r p d : ℝ} (hr : 0 < r) (hp : 0 < p) (hd : 0 < d) (G : ℕ) (h : ℝ) :
    (∃ g ∈ Ico 1 G, r < pdRate G p d g ∧ r * h < 1) ↔
      ⌊r * p⌋₊ + ⌊r * d⌋₊ + 2 ≤ G ∧ r * h < 1 := by
  have stage (g : ℕ) (hg : g ≤ G) : r < pdRate G p d g ↔
      ⌊r * p⌋₊ < g ∧ ⌊r * d⌋₊ < G - g := by
    rw [pdRate, lt_min_iff, lt_div_iff₀ hp, lt_div_iff₀ hd, Nat.floor_lt (mul_pos hr hp).le,
      Nat.floor_lt (mul_pos hr hd).le, Nat.cast_sub hg]
  constructor
  · rintro ⟨g, hg, hs, hl⟩
    have hgG := (mem_Ico.mp hg).2.le
    obtain ⟨h₁, h₂⟩ := (stage _ hgG).1 hs
    exact ⟨by omega, hl⟩
  · rintro ⟨hs, hl⟩
    exact ⟨⌊r * p⌋₊ + 1, mem_Ico.mpr ⟨by omega, by omega⟩,
      (stage _ (by omega)).2 ⟨by omega, by omega⟩, hl⟩

/-- At two and four GPUs the optimal split uses one prefill GPU. Loss is relative to pooling. -/
theorem small_cluster_pooling_loss :
    let best := fun (G : ℕ) (r : ℝ) => IsGreatest
      ((fun g : ℕ => pdRate G 1 9 g) '' Set.Ico 1 G) r
    best 2 (1 / 9) ∧ best 4 (1 / 3) ∧ (2 / 10 : ℝ) = 1 / 5 ∧
      1 - (1 / 9) / (2 / 10 : ℝ) = 4 / 9 ∧ 1 - (1 / 3) / (4 / 10 : ℝ) = 1 / 6 := by
  have two := (integer_split_bracket (G := 2) (by decide) (p := 1) (d := 9)
    (by norm_num) (by norm_num)).2.2
  have four := (integer_split_bracket (G := 4) (by decide) (p := 1) (d := 9)
    (by norm_num) (by norm_num)).2.2
  have hf : ⌊(2 / 5 : ℝ)⌋₊ = 0 := Nat.floor_eq_zero.2 (by norm_num)
  norm_num [clampSplit, pdRate] at two four ⊢
  norm_num [hf] at four
  exact ⟨two, four⟩

/-- Exact serialized handoff deadline, including the one-time startup and recurrent image. -/
theorem link_deadline_iff {B : ℝ} (hB : 0 < B) (M L m ℓ A : ℝ) :
    (M + L * m) / B + ℓ ≤ A ↔ L * m ≤ B * (A - ℓ) - M := by
  rw [← le_sub_iff_add_le, div_le_iff₀ hB]
  constructor <;> intro h <;> linarith

/-- Last feasible token counts at 12.5, 25, 50 and 450 GB/s. The 10 ms budget includes
10 μs startup. Each equivalence also certifies the first infeasible integer length. -/
theorem audited_context_limits (L : ℕ) :
    let fits := fun (B M m : ℕ) => M + L * m ≤ (10000 - 10) * B
    let row := fun M m a b c d =>
      (fits 12500 M m ↔ L ≤ a) ∧ (fits 25000 M m ↔ L ≤ b) ∧
      (fits 50000 M m ↔ L ≤ c) ∧ (fits 450000 M m ↔ L ≤ d)
    row 117669888 26112 275 5058 14622 167655 ∧
    row 33619968 8448 10801 25583 55146 528158 ∧
    row 46054656 8448 9330 24111 53674 526686 ∧
    row 0 70272 1777 3554 7108 63972 := by
  dsimp only
  repeat' constructor <;> omega

/-! ## Ordered prefill and transfer streams -/

/-- Time spent computing the listed layers on the prefill stream. -/
def prefillTime (layers : List (ℝ × ℝ)) : ℝ := (layers.map Prod.fst).sum

/-- Time spent sending the listed layers on the bottleneck link. -/
def sendTime (layers : List (ℝ × ℝ)) : ℝ := (layers.map Prod.snd).sum

/-- Earliest finish for an ordered link, given its busy time and the prefill prefix time. -/
def pipeFinish (p₀ f₀ : ℝ) : List (ℝ × ℝ) → ℝ
  | [] => f₀
  | (p, x) :: rest => pipeFinish (p₀ + p) (max (p₀ + p) f₀ + x) rest

private theorem pipe_deadline (layers : List (ℝ × ℝ)) (p₀ f₀ t : ℝ) :
    pipeFinish p₀ f₀ layers ≤ t ↔ f₀ + sendTime layers ≤ t ∧
      ∀ m < layers.length,
        p₀ + prefillTime (layers.take (m + 1)) + sendTime (layers.drop m) ≤ t := by
  induction layers generalizing p₀ f₀ with
  | nil => simp [pipeFinish, sendTime]
  | cons l ls ih =>
    rcases l with ⟨p, x⟩
    rw [pipeFinish, ih]
    simp only [List.length_cons, Nat.forall_lt_succ_left', List.take_succ_cons,
      List.drop_succ_cons, List.take_zero, List.drop_zero, prefillTime, sendTime,
      List.map_cons, List.sum_cons, List.map_nil, List.sum_nil, add_zero]
    rw [← le_sub_iff_add_le, ← le_sub_iff_add_le, max_le_iff]
    constructor
    · rintro ⟨⟨h₁, h₂⟩, h₃⟩
      exact ⟨by linarith, by linarith, fun m hm => by linarith [h₃ m hm]⟩
    · rintro ⟨h₁, h₂, h₃⟩
      exact ⟨⟨by linarith, by linarith⟩, fun m hm => by linarith [h₃ m hm]⟩

/-- The maximum ranges over the inherited link work and one critical path per layer.
Inserting the inherited candidate also covers the empty schedule. -/
theorem pipe_finish_closed_form (layers : List (ℝ × ℝ)) (p₀ f₀ : ℝ) :
    let paths := (range layers.length).image fun m =>
      p₀ + prefillTime (layers.take (m + 1)) + sendTime (layers.drop m)
    pipeFinish p₀ f₀ layers =
      (insert (f₀ + sendTime layers) paths).max' (insert_nonempty _ _) := by
  apply eq_of_forall_ge_iff
  intro t
  simp [pipe_deadline, max'_le_iff]

private theorem finish_append (ls rs : List (ℝ × ℝ)) (p f : ℝ) :
    pipeFinish p f (ls ++ rs) = pipeFinish (p + prefillTime ls) (pipeFinish p f ls) rs := by
  induction ls generalizing p f with
  | nil => simp [prefillTime, pipeFinish]
  | cons l ls ih =>
    rcases l with ⟨a, x⟩
    simp [pipeFinish, ih, prefillTime, add_assoc]

private theorem prefill_split (ls : List (ℝ × ℝ)) (m : ℕ) :
    prefillTime (ls.take m) + prefillTime (ls.drop m) = prefillTime ls := by
  simp [prefillTime, ← List.sum_append]

/-- With the last layer displayed separately, each earlier suffix must finish sending within
the remaining prefill window. The final send then accounts for the entire exposed transfer. -/
theorem zero_backlog_iff_suffix (ls : List (ℝ × ℝ)) (last : ℝ × ℝ)
    (hp : ∀ l ∈ ls ++ [last], 0 ≤ l.1) :
    pipeFinish 0 0 (ls ++ [last]) = prefillTime (ls ++ [last]) + last.2 ↔
      ∀ m < ls.length, sendTime (ls.drop m) ≤ prefillTime (ls.drop (m + 1)) + last.1 := by
  rw [finish_append]
  simp only [pipeFinish, prefillTime, List.map_append, List.sum_append, List.map_cons,
    List.map_nil, List.sum_cons, List.sum_nil, add_zero, zero_add, add_left_inj, max_eq_left_iff]
  change pipeFinish 0 0 ls ≤ prefillTime ls + last.1 ↔
    ∀ m < ls.length, sendTime (ls.drop m) ≤ prefillTime (ls.drop (m + 1)) + last.1
  rw [pipe_deadline]
  simp only [zero_add]
  constructor
  · rintro ⟨_, cuts⟩ m hm
    linarith [cuts m hm, prefill_split ls (m + 1)]
  · intro cuts
    refine ⟨?_, fun m hm => by linarith [cuts m hm, prefill_split ls (m + 1)]⟩
    cases ls with
    | nil => simpa [sendTime, prefillTime] using hp last (by simp)
    | cons l ls =>
      have h := cuts 0 (by simp)
      simp only [List.drop_zero, List.drop_succ_cons] at h
      have hn := hp l (by simp)
      simp only [prefillTime, List.map_cons, List.sum_cons] at h ⊢
      linarith

private theorem finish_of_chain (ls : List (ℝ × ℝ)) (last : ℝ × ℝ) (t f : ℝ)
    (hc : (ls ++ [last]).IsChain (fun j k => j.2 ≤ k.1))
    (hready : f ≤ t + (ls.headD last).1) :
    pipeFinish t f (ls ++ [last]) = t + prefillTime (ls ++ [last]) + last.2 := by
  induction ls generalizing t f with
  | nil =>
    change f ≤ t + last.1 at hready
    simp [pipeFinish, prefillTime, max_eq_left hready]
  | cons l ls ih =>
    rcases l with ⟨p, x⟩
    have hnext : x ≤ (ls.headD last).1 := by
      cases ls <;> exact (List.isChain_cons_cons.mp hc).1
    have free : f ≤ t + p := hready
    rw [List.cons_append, pipeFinish, max_eq_left free, ih _ _ hc.tail (by linarith)]
    simp [prefillTime, add_assoc]

/-- Every send fitting in the next layer's compute window suffices for zero exposed backlog. -/
theorem pairwise_overlap_suffices (ls : List (ℝ × ℝ)) (last : ℝ × ℝ)
    (hp : 0 ≤ (ls.headD last).1) (hc : (ls ++ [last]).IsChain (fun j k => j.2 ≤ k.1)) :
    pipeFinish 0 0 (ls ++ [last]) = prefillTime (ls ++ [last]) + last.2 := by
  simpa using finish_of_chain ls last 0 0 hc (by simpa using hp)

/-- The first send overruns the second prefill, and the third prefill clears the backlog. -/
theorem suffix_overlap_witness :
    let ls : List (ℝ × ℝ) := [(1, 2), (1, 1)]
    let last : ℝ × ℝ := (3, 1)
    pipeFinish 0 0 (ls ++ [last]) = 6 ∧ prefillTime (ls ++ [last]) + last.2 = 6 ∧
      (∀ m < ls.length, sendTime (ls.drop m) ≤ prefillTime (ls.drop (m + 1)) + last.1) ∧
      ¬ (ls ++ [last]).IsChain (fun j k => j.2 ≤ k.1) := by
  intro ls last
  have ht : pipeFinish 0 0 (ls ++ [last]) = 6 := by norm_num [ls, last, pipeFinish]
  have hp : prefillTime (ls ++ [last]) + last.2 = 6 := by norm_num [ls, last, prefillTime]
  refine ⟨ht, hp, (zero_backlog_iff_suffix ls last ?_).1 (ht.trans hp.symm), ?_⟩
  · simp [ls, last]
  · norm_num [ls, last, List.isChain_cons_cons]

/-- Repeating the same ordered block permits a closed form in the per-block compute and send times. -/
private theorem repeated_block (block : List (ℝ × ℝ)) (P S C : ℝ)
    (hp : prefillTime block = P) (hC : S ≤ C)
    (step : ∀ t f, pipeFinish t f block = max (t + C) (f + S)) (n : ℕ) :
    pipeFinish 0 0 (List.replicate (n + 1) block).flatten =
      n * P + C + n * max 0 (S - P) := by
  have prefixTime (k : ℕ) : prefillTime (List.replicate k block).flatten = k * P := by
    induction k with
    | zero => simp [prefillTime]
    | succ k ih =>
      rw [List.replicate_succ, List.flatten_cons]
      change (List.map Prod.fst (block ++ _)).sum = _
      rw [List.map_append, List.sum_append]
      change prefillTime block + prefillTime _ = _
      rw [hp, ih, Nat.cast_succ]
      ring
  induction n with
  | zero => simp [step, max_eq_left hC]
  | succ n ih =>
    rw [List.replicate_succ', List.flatten_append]
    simp only [List.flatten_cons, List.flatten_nil, List.append_nil]
    rw [finish_append, prefixTime, zero_add, ih, step, Nat.cast_succ]
    have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    simp only [max_def]
    split_ifs <;> nlinarith

/-- For `n + 1` uniform layers, the first exposed send is followed by `n` positive overruns. -/
theorem uniform_exposed_transfer {p : ℝ} (hp : 0 ≤ p) (x : ℝ) (n : ℕ) :
    pipeFinish 0 0 (List.replicate (n + 1) (p, x)) - (n + 1) * p =
      x + n * max 0 (x - p) := by
  have h := repeated_block [(p, x)] p x (p + x) (by simp [prefillTime]) (by linarith)
    (fun t f => by simp [pipeFinish, max_add, add_assoc]) n
  have flat (k : ℕ) : (List.replicate k [(p, x)]).flatten = List.replicate k (p, x) := by
    induction k with
    | zero => rfl
    | succ k ih => simp [List.replicate_succ, ih]
  rw [flat] at h
  linarith

/-- At 48 and 61 layers, serial exposed transfer divided by streamed exposure is exactly the
layer count whenever a positive send fits under one prefill layer. -/
theorem uniform_stall_reduction {p x : ℝ} (hx : 0 < x) (hxp : x ≤ p) :
    let reduction := fun n : ℕ => (n * x) / (pipeFinish 0 0 (List.replicate n (p, x)) - n * p)
    reduction 48 = 48 ∧ reduction 61 = 61 := by
  have ratio (k : ℕ) : ((k + 1 : ℕ) : ℝ) * x /
      (pipeFinish 0 0 (List.replicate (k + 1) (p, x)) - ((k + 1 : ℕ) : ℝ) * p) = k + 1 := by
    rw [Nat.cast_succ, uniform_exposed_transfer (hx.le.trans hxp), max_eq_left (sub_nonpos.2 hxp)]
    simp [hx.ne']
  exact ⟨by convert ratio 47 using 1; norm_num, by convert ratio 60 using 1; norm_num⟩

/-- In twelve GDN/GDN/GDN/QSA quartets, the maximum of the four within-quartet candidates
and eleven possible inter-quartet overruns determine the exact makespan. -/
theorem qfn_quartet_makespan {a : ℝ} (ha : 0 ≤ a) (b u v : ℝ) :
    let block := [(a, u), (a, u), (a, u), (b, v)]
    pipeFinish 0 0 (List.replicate 12 block).flatten =
      36 * a + 12 * b + v + max 0 (max (u - b) (max (2 * u - a - b) (3 * u - 2 * a - b))) +
        11 * max 0 (3 * u + v - 3 * a - b) := by
  intro block
  let P := 3 * a + b
  let S := 3 * u + v
  let W := max 0 (max (u - b) (max (2 * u - a - b) (3 * u - 2 * a - b)))
  have hC : S ≤ P + v + W := by
    have h := (le_max_right (2 * u - a - b) (3 * u - 2 * a - b)).trans
      ((le_max_right (u - b) _).trans (le_max_right 0 _))
    dsimp [P, S, W]
    linarith
  have step (t f : ℝ) : pipeFinish t f block = max (t + (P + v + W)) (f + S) := by
    apply eq_of_forall_ge_iff
    intro z
    simp only [block, pipeFinish, P, S, W, max_add, add_max, max_le_iff, and_assoc]
    constructor <;> rintro ⟨h₁, h₂, h₃, h₄, h₅⟩ <;>
      exact ⟨by linarith, by linarith, by linarith, by linarith, by linarith⟩
  rw [repeated_block block P S (P + v + W) (by simp [block, prefillTime, P]; ring) hC step 11]
  dsimp [P, S, W]
  ring_nf

/-- Single-bank GDN geometry, Epoch-8 column scales and pending records, and smooth per-token
KV payloads. The QSA costs sum over twelve layers and MLA over the 61-layer V3 trunk. -/
theorem state_byte_ledgers :
    let conv := 4 * 3 * (16 + 16 + 48) * 128
    let raw := conv + 4 * 48 * 128 ^ 2
    let epoch := fun phase : ℕ => conv + 48 * (128 ^ 2 + 4 * 128 + 1028 * phase)
    raw = 3268608 ∧ 36 * raw = 117669888 ∧ epoch 0 = 933888 ∧ 36 * epoch 0 = 33619968 ∧
      epoch 7 = 1279296 ∧ 36 * epoch 7 = 46054656 ∧ 12 * 2176 = 26112 ∧ 12 * 704 = 8448 ∧
      61 * (512 + 64) * 2 = 70272 := by decide

/-! ## Hierarchical dispatch, synchronous load and replica placement -/

/-- One activation per distinct destination bounds inter-node traffic. For a nonempty remote
selection the payload width cancels, giving the exact gain and its node-cap lower bound. -/
theorem hierarchical_dispatch_bound {E N : Type*} [DecidableEq N] (A : Finset E) (node : E → N)
    (M : ℕ) (hM : (A.image node).card ≤ M) :
    let m := (A.image node).card
    m ≤ min A.card M ∧ (A.Nonempty → ∀ w : ℝ, 0 < w →
      (A.card * w) / (m * w) = (A.card : ℝ) / m ∧ (A.card : ℝ) / M ≤ (A.card : ℝ) / m) := by
  intro m
  refine ⟨le_min card_image_le hM, fun hn w hw => ?_⟩
  have hm : 0 < m := card_pos.2 (hn.image node)
  exact ⟨mul_div_mul_right _ _ hw.ne',
    div_le_div_of_nonneg_left (by positivity) (by exact_mod_cast hm) (by exact_mod_cast hM)⟩

/-- With all eight experts remote on at most four nodes, both dispatch-factor endpoints occur. -/
theorem v3_dispatch_range :
    let gain := fun node : Fin 8 → Fin 4 => (8 : ℚ) / (univ.image node).card
    (∀ node, 2 ≤ gain node ∧ gain node ≤ 8) ∧
      (∃ node, gain node = 2) ∧ ∃ node, gain node = 8 := by
  intro gain
  let stripe (i : Fin 8) : Fin 4 := ⟨i.val % 4, Nat.mod_lt _ (by decide)⟩
  have onto : Function.Surjective stripe := fun y =>
    ⟨⟨y.val, by omega⟩, Fin.ext (Nat.mod_eq_of_lt y.isLt)⟩
  refine ⟨fun node => ?_, ⟨stripe, by norm_num [gain, image_univ_of_surjective onto]⟩,
    ⟨fun _ => 0, by simp [gain, image_const univ_nonempty]⟩⟩
  have hm := card_pos.2 (univ_nonempty.image node)
  have hM : (univ.image node).card ≤ 4 := card_le_univ _
  have pos : (0 : ℚ) < (univ.image node).card := by exact_mod_cast hm
  have lower : (1 : ℚ) ≤ (univ.image node).card := by exact_mod_cast hm
  have upper : ((univ.image node).card : ℚ) ≤ 4 := by exact_mod_cast hM
  exact ⟨(le_div_iff₀ pos).2 (by linarith), (div_le_iff₀ pos).2 (by linarith)⟩

/-- Subtotals save return bytes exactly when their width premium is below the routes per node.
Four 128-bit subtotals already exceed ten FP32 term vectors at width 2560. -/
theorem combine_subtotal_crossover {m term : ℝ} (hm : 0 < m) (ht : 0 < term) (k sub : ℝ) :
    (m * sub < k * term ↔ sub / term < k / m) ∧
      4 * (16 * 2560) = (163840 : ℕ) ∧ 10 * (4 * 2560) = (102400 : ℕ) ∧
      (102400 : ℕ) < 163840 := by
  rw [div_lt_div_iff₀ ht hm, mul_comm sub m]
  obtain ⟨_, _, _, _, _, flat, subtotal, cost⟩ :=
    MoEPrefetchAndExactSuperaccumulators.superaccumulator_wire_crossover 10
  exact ⟨Iff.rfl, subtotal, flat, cost⟩

/-- Ceiling division of a population across a positive number of ranks. -/
abbrev ceilDiv := MTPTileAndThroughput.passes

/-- Conservation lower-bounds both the busiest rank and the normalized barrier time.
The bound applies to realized rank loads under any routing distribution, including Zipf. -/
theorem barrier_straggler_bound {P : ℕ} (hP : 0 < P) (B k : ℕ) (load : Fin P → ℕ)
    (conserve : ∑ i, load i = B * k) :
    let peak := univ.sup load
    B * k ≤ P * peak ∧ ceilDiv (B * k) P ≤ peak ∧
      (0 < B * k → 1 ≤ (P * peak : ℕ) / ((B * k : ℕ) : ℝ)) := by
  intro peak
  have bound : B * k ≤ P * peak := calc
    _ = ∑ i, load i := conserve.symm
    _ ≤ ∑ _ : Fin P, peak := sum_le_sum fun i hi => le_sup (f := load) hi
    _ = _ := by simp
  refine ⟨bound, (MTPTileAndThroughput.passes_le_iff _ _ _ hP).2 (by rwa [mul_comm peak]), ?_⟩
  intro hn
  apply (le_div_iff₀ (by exact_mod_cast hn)).2
  rw [one_mul]
  exact_mod_cast bound

/-- Each expert's assignments sum to its demand and vanish off its eligible ranks.
Summing any subset across the union of its replicas gives an integer lower bound on peak load. -/
theorem replica_cut_bound {E : Type*} {P : ℕ} (U : Finset E) (hu : U.Nonempty)
    (eligible : E → Finset (Fin P)) (he : ∀ e ∈ U, (eligible e).Nonempty)
    (n : E → ℕ) (assigned : E → Fin P → ℕ) (load : Fin P → ℕ)
    (row : ∀ e ∈ U, ∑ i, assigned e i = n e)
    (support : ∀ e ∈ U, ∀ i ∉ eligible e, assigned e i = 0)
    (col : ∀ i, ∑ e ∈ U, assigned e i ≤ load i) :
    ceilDiv (∑ e ∈ U, n e) (U.biUnion eligible).card ≤ univ.sup load := by
  let R := U.biUnion eligible
  have hR : 0 < R.card := card_pos.2 (hu.biUnion he)
  have restrict (e) (heU : e ∈ U) : n e = ∑ i ∈ R, assigned e i := by
    rw [← row e heU]
    exact (sum_subset (subset_univ R) fun i _ hi =>
      support e heU i (fun hi' => hi (mem_biUnion.mpr ⟨e, heU, hi'⟩))).symm
  apply (MTPTileAndThroughput.passes_le_iff _ _ _ hR).2
  calc
    _ = ∑ e ∈ U, ∑ i ∈ R, assigned e i := sum_congr rfl restrict
    _ = ∑ i ∈ R, ∑ e ∈ U, assigned e i := sum_comm
    _ ≤ ∑ _i ∈ R, univ.sup load := sum_le_sum fun i _ => (col i).trans (le_sup (mem_univ i))
    _ = _ := by simp [R, mul_comm]

/-- Moving any of the hottest expert's six assignments cannot reduce the pinned ten.
Moving two assignments of a five instead reaches the conservation lower bound of eight. -/
theorem hottest_replica_failure :
    let hot := fun moved : ℕ => max (6 - moved) (5 + 5 + moved)
    let cool := fun moved : ℕ => max (6 + moved) (5 + (5 - moved))
    hot 0 = 10 ∧ (∀ m ≤ 6, 10 ≤ hot m) ∧ cool 2 = 8 ∧ cool 2 < hot 0 ∧
      ∀ i j : ℕ, i + j = 6 + 5 + 5 → 8 ≤ max i j := by
  dsimp only
  exact ⟨rfl, by omega, rfl, by decide, by omega⟩

/-! ## Cache affinity and queueing -/

/-- The warm node wins exactly when its queue premium is less than its service saving.
Linear prefill with an idle cold node saves the slope times the restorable prefix length. -/
theorem warm_affinity_threshold (Q₁ Q₂ w c a L hit : ℝ) :
    (Q₁ + w < Q₂ + c ↔ Q₁ - Q₂ < c - w) ∧
      (Q₁ + a * (L - hit) < a * L ↔ Q₁ < a * hit) := by
  constructor <;> constructor <;> intro h <;> linarith

/-- At wait 80 the suffix-only quadratic estimate chooses warm, while charging attention
against the retained eight tokens chooses cold. -/
theorem quadratic_suffix_reversal :
    let cold : ℕ := 10 ^ 2
    let naive := (10 - 8 : ℕ) ^ 2
    let warm := cold - 8 ^ 2
    naive = 4 ∧ warm = 36 ∧ 80 + naive < cold ∧ cold < 80 + warm := by decide

/-- Waiting time just before arrival number `j`, with arrival zero seeing an empty warm node. -/
def convoyWait (s a : ℝ) : ℕ → ℝ
  | 0 => 0
  | j + 1 => max 0 (convoyWait s a j + s - a)

/-- Every solution of the warm-only queue recurrence grows linearly and eventually exceeds
every real wait bound when service takes longer than the interarrival interval. -/
theorem convoy_growth {s a : ℝ} (h : a < s) (Q : ℕ → ℝ) (h₀ : Q 0 = 0)
    (step : ∀ j, Q (j + 1) = max 0 (Q j + s - a)) :
    (∀ j : ℕ, Q j = j * (s - a)) ∧ ∀ bound : ℝ, ∃ N : ℕ, ∀ j ≥ N, bound < Q j := by
  have hd := sub_pos.mpr h
  have exactWait (j : ℕ) : Q j = j * (s - a) := by
    induction j with
    | zero => simpa using h₀
    | succ j ih =>
      rw [step, ih, max_eq_right (by linarith [mul_nonneg (Nat.cast_nonneg (α := ℝ) j) hd.le]),
        Nat.cast_succ]
      ring
  refine ⟨exactWait, fun bound => ?_⟩
  obtain ⟨N, hN⟩ := exists_nat_gt (bound / (s - a))
  refine ⟨N, fun j hj => ?_⟩
  rw [exactWait]
  exact (div_lt_iff₀ hd).mp (hN.trans_le (by exact_mod_cast hj))

/-- Unit warm service and arrivals every three quarters give a wait of 250 at arrival 1000. -/
theorem convoy_thousand : convoyWait 1 (3 / 4) 1000 = 250 := by
  have h := (convoy_growth (s := 1) (a := 3 / 4) (by norm_num) (convoyWait 1 (3 / 4))
    rfl (fun _ => rfl)).1 1000
  norm_num at h
  exact h

/-- Completion times for two simultaneous arrivals dispatched in order. A true choice uses
the first node. The second request waits exactly when the choices coincide. -/
def twoCompletions (A B : ℕ × ℕ) (first second : Bool) : ℕ × ℕ :=
  let a := if first then A.1 else A.2
  let b := if second then B.1 else B.2
  (a, (if first = second then a else 0) + b)

/-- Both greedy choices strictly minimize current completion time. Redirecting the first
request improves both total completion time and makespan. -/
theorem routing_pareto_counterexample :
    let run := twoCompletions (2, 3) (4, 100)
    let greedy := run true true
    let split := run false true
    let total := fun t : ℕ × ℕ => t.1 + t.2
    let peak := fun t : ℕ × ℕ => max t.1 t.2
    greedy.1 < split.1 ∧ greedy.2 < (run true false).2 ∧
      greedy = (2, 6) ∧ split = (3, 4) ∧
      total greedy = 8 ∧ total split = 7 ∧ peak greedy = 6 ∧ peak split = 4 ∧
      total split < total greedy ∧ peak split < peak greedy := by decide

end

end MLResearch.DisaggregatedPDAndDeepEP
