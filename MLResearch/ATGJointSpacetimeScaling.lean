/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Chord v2 joint spacetime budgets

Scalar work, live slots, activation word-distance and chain traffic have distinct
ledgers. The growth bounds concern complete refresh periods. Matched stopping
times and effective hardware rates are separate hypotheses.
-/

namespace MLResearch.ATGJointSpacetimeScaling

open Finset

/-! ## Layer and sequence cuts -/

theorem sum_odd_fold (L : ℕ) :
    ∑ i ∈ range L, (2 * L - 1 - 2 * i) = L ^ 2 := by
  induction L with
  | zero => simp
  | succ L ih =>
    rw [sum_range_succ']
    have h (i : ℕ) : 2 * (L + 1) - 1 - 2 * (i + 1) = 2 * L - 1 - 2 * i := by omega
    simp only [h, ih, mul_zero, tsub_zero]
    rw [show 2 * (L + 1) - 1 = 2 * L + 1 by omega]
    ring

theorem sum_turn_fold (L : ℕ) :
    ∑ i ∈ range L, 2 * (L - i) = L * (L + 1) := by
  induction L with
  | zero => simp
  | succ L ih =>
    rw [sum_range_succ']
    simp only [Nat.add_sub_add_right, ih, tsub_zero]
    ring

private theorem twice_prefix (n : ℕ) : 2 * (∑ j ∈ range n, j) + n = n ^ 2 := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ]
    linarith

theorem prefix_sum (n : ℕ) : ∑ j ∈ range n, j = n * (n - 1) / 2 := by
  have h := twice_prefix n
  rw [Nat.mul_sub, mul_one, ← sq]
  omega

theorem cross_cut_sum (n : ℕ) :
    ∑ j ∈ range n, min j (n - j) = n ^ 2 / 4 := by
  induction n using Nat.twoStepInduction with
  | zero => simp
  | one => simp
  | more n ih _ =>
    rw [sum_range_succ', sum_range_succ]
    have h (j : ℕ) (hj : j ∈ range n) :
        min (j + 1) (n + 2 - (j + 1)) = min j (n - j) + 1 := by
      rw [mem_range] at hj
      omega
    rw [sum_congr rfl h, sum_add_distrib, ih, sum_const, card_range, smul_eq_mul]
    rw [show (n + 2) ^ 2 = n ^ 2 + 4 * (n + 1) by ring]
    omega

/-- Removing stride one leaves the same two sweeps on half as many endpoints. -/
def scanEdges : ℕ → ℕ
  | 0 => 0
  | p + 1 => scanEdges p + 2 ^ p + (2 ^ p - 1)

/-- Every surviving edge doubles its length. -/
def scanSpan : ℕ → ℕ
  | 0 => 0
  | p + 1 => 2 * scanSpan p + 2 ^ p + (2 ^ p - 1)

theorem dyadic_edges (p : ℕ) : scanEdges p = 2 * 2 ^ p - 2 - p := by
  suffices scanEdges p + 2 + p = 2 * 2 ^ p by omega
  induction p with
  | zero => rfl
  | succ p ih =>
    have : 0 < 2 ^ p := by positivity
    rw [scanEdges, pow_succ]
    omega

theorem dyadic_span (p : ℕ) (hp : 1 ≤ p) : scanSpan p = 2 ^ p * (p - 1) + 1 := by
  induction p, hp using Nat.le_induction with
  | base => rfl
  | succ p hp ih =>
    have : 0 < 2 ^ p := by positivity
    rw [scanSpan, ih, pow_succ, Nat.mul_sub, mul_one, Nat.add_sub_cancel]
    have h := Nat.mul_le_mul_left (2 ^ p) hp
    rw [mul_one] at h
    rw [mul_right_comm (2 ^ p) 2 p]
    omega

theorem span_overhead (p : ℕ) (hp : 2 ≤ p) :
    scanSpan p = (2 ^ p - 1) * (p - 1) + p ∧
    scanSpan p = (2 ^ p - 1) + (2 ^ p * (p - 2) + 2) ∧ 2 ^ p - 1 < scanSpan p := by
  have hn : 0 < 2 ^ p := by positivity
  rw [dyadic_span p (by omega)]
  constructor
  · have := Nat.le_mul_of_pos_left (p - 1) hn
    rw [Nat.sub_mul, one_mul]
    omega
  · rw [show p - 1 = p - 2 + 1 by omega, Nat.mul_add, mul_one]
    omega

/-! ## Exact scalar ledgers -/

/-- Architecture, sequence, and hardware-cost shape parameters for a model instance. -/
structure Shape where
  /-- Binary logarithm of the sequence length (`N = 2^p`). -/
  p : ℕ
  /-- Model hidden dimension `d`. -/
  d : ℕ
  /-- Number of layers `L`. -/
  L : ℕ
  /-- Microbatch size `B`. -/
  batch : ℕ
  /-- Number of dense attention heads. -/
  heads : ℕ
  /-- Dense feed-forward intermediate width. -/
  ff : ℕ
  /-- First Monarch leg block factor `a`. -/
  a : ℕ
  /-- Second Monarch leg block factor `b`. -/
  b : ℕ
  /-- Vocabulary size `V`. -/
  vocab : ℕ
  /-- LM-head token chunk size. -/
  chunk : ℕ
  /-- Number of dense relative-position bias buckets. -/
  buckets : ℕ
  /-- Number of causal induction hits in the batch. -/
  hits : ℕ

/-- Execution schedule mode for the dense Transformer comparator. -/
inductive Mode
  | gd | material | stream | checkpoint
  deriving DecidableEq

/-- Whether the dense schedule streams attention scores rather than materializing them. -/
def Mode.streamed : Mode → Bool
  | .stream | .checkpoint => true
  | _ => false

/-- Exact per-step work, periodic refresh, parameter, peak-slot, and fold-wire ledger. -/
structure Ledger where
  /-- Scalar arithmetic operations for a regular training step. -/
  cost : ℕ
  /-- Additional scalar operations incurred on a metric-refresh step. -/
  refresh : ℕ
  /-- Total trainable parameter count. -/
  params : ℕ
  /-- Peak simultaneously live scalar and index slots. -/
  peak : ℕ
  /-- Saved-boundary fold wire volume across the reversible/layer tape. -/
  fold : ℕ

/-- The first step refreshes. The normal step already pays for both solves. -/
def Ledger.run (x : Ledger) (τ T : ℕ) : ℕ :=
  T * x.cost + ((T + τ - 1) / τ) * x.refresh

/-- Total arithmetic operations across one full `τ`-step refresh period. -/
def Ledger.period (x : Ledger) (τ : ℕ) : ℕ := τ * x.cost + x.refresh

/-- Scalar operations for one `k × k` triangular solve step in `LegOpt`. -/
def solve (k : ℕ) := 2 * k ^ 3 + 2 * k ^ 2 + 3

/-- Scalar operations for one `k × k` Gram EMA and Cholesky refresh in `LegOpt`. -/
def refreshBlock (k : ℕ) :=
  k ^ 2 * (2 * k + 4) + k + k * (k + 1) / 2 + (k - 1) * k * (k + 1) / 3

namespace Shape

variable (x : Shape)

/-- Sequence length `N = 2^p`. -/
def n := 2 ^ x.p
/-- Total batch tokens `m = B * N`. -/
def m := x.batch * x.n
/-- Residual stream size `t = m * d`. -/
def t := x.m * x.d
/-- Half-width reversible stream size `h = d / 2`. -/
def h := x.d / 2
/-- Number of induction-routed channels `c = h / 2`. -/
def c := x.h / 2
/-- Number of causal scan lanes `s = h - c`. -/
def lanes := x.h - x.c
/-- Routing plan size in slots (`m` when routing lanes exist, else `0`). -/
def plan := if x.c = 0 then 0 else x.m
/-- Last-seen token table size (`vocab` when routing lanes exist, else `0`). -/
def table := if x.c = 0 then 0 else x.vocab
/-- Active hit count (`hits` when routing lanes exist, else `0`). -/
def validHits := if x.c = 0 then 0 else x.hits

/-- Exact arithmetic operations for the shared LM head and embedding lookup/VJP. -/
def headCost :=
  x.m * (6 * x.vocab * x.d + 6 * x.vocab + 10 + 9 * x.d) +
    ((x.m + x.chunk - 1) / x.chunk) * x.d * x.vocab + 2

/-- Peak live scalar slots during the chunked LM-head forward/backward pass. -/
def headLive := 3 * x.t + x.m + min x.chunk x.m * x.vocab

/-- Total causal attention score entries across batch and heads. -/
def scores := x.batch * x.heads * (x.n * (x.n + 1) / 2)
/-- Dense Transformer per-layer projection and feed-forward weight count. -/
def denseW := 4 * x.d ^ 2 + 2 * x.d * x.ff
/-- Total dense Transformer trainable parameter count. -/
def denseP := x.L * (x.denseW + x.heads * x.buckets) + 2 * x.vocab * x.d

/-- Dense Transformer per-layer forward scalar operation count. -/
def denseF :=
  2 * x.m * x.denseW + 2 * x.m * (3 * x.d + 4) + 2 * x.t + x.m * x.ff +
    x.scores * (4 * (x.d / x.heads) + 6) + x.m * x.heads

/-- Dense Transformer per-layer backward scalar operation count (before score rebuild). -/
def denseB :=
  4 * x.m * x.denseW + 2 * x.m * (5 * x.d + 1) + 4 * x.t + 3 * x.m * x.ff +
    x.scores * (8 * (x.d / x.heads) + 6)

/-- Per-layer score-recomputation arithmetic overhead for streamed attention. -/
def rebuild := x.scores * (2 * (x.d / x.heads) + 5)

/-- Per-layer saved activation tape size for materialized or streamed dense attention. -/
def tape (stream : Bool) :=
  x.m * (6 * x.d + x.ff + 2) + if stream then 2 * x.m * x.heads else x.scores

/-- Truncation of the second candidate at zero preserves this maximum. -/
def scratch (stream : Bool) :=
  max (2 * x.t + x.m * x.ff)
    (5 * x.t + x.n * (if stream then 2 else 1) - x.m * (x.d + x.ff + 1))

/-- Peak dynamic activation and backward scratch slots for dense schedule `r`. -/
def denseCache (r : Mode) :=
  if r = .checkpoint then
    max (x.L * x.t + x.headLive)
      ((x.L - 1) * x.t + x.tape true + max (x.scratch true) (3 * x.t))
  else
    x.L * x.tape r.streamed + max (x.scratch r.streamed) x.headLive

/-- Complete scalar ledger for the dense Transformer under schedule `r`. -/
def dense (r : Mode) : Ledger where
  cost := x.headCost + x.L * (x.denseF + x.denseB) +
    (if r = .gd then 2 * x.denseP else 15 * x.denseP + 8) +
    (if r.streamed then x.L * x.rebuild else 0) +
    (if r = .checkpoint then x.L * x.denseF else 0)
  refresh := 0
  params := x.denseP
  peak := 2 * x.denseP + (if r = .gd then 0 else 2 * x.denseP) + 2 * x.m + x.denseCache r
  fold := x.L ^ 2 * (if r = .checkpoint then x.t else x.tape r.streamed)

/-- `Chord` per-layer Monarch weight count across both shear branches. -/
def chordW := 2 * x.h * (x.a + x.b)
/-- Total `Chord` trainable parameter count. -/
def chordP := x.L * (x.chordW + 2 * x.lanes + 2 * x.table) + 2 * x.vocab * x.d
/-- Total dyadic Blelloch scan edges across the batch. -/
def links := x.batch * scanEdges x.p

/-- `Chord` per-layer forward (or reverse-reconstruction) scalar operation count. -/
def chordF :=
  2 * x.m * x.chordW + 5 * x.m * x.h + x.lanes * (x.p + 2 + x.m + 2 * x.links) +
    x.validHits * (4 + x.c)

/-- `Chord` per-layer backward VJP scalar operation count. -/
def chordB :=
  4 * x.m * x.chordW + 5 * x.m * x.h +
    x.lanes * (2 * x.links + 4 * x.m + 2 * (x.m - x.batch) + 3) +
    x.validHits * (4 * x.c + 5)

/-- Aggregate per-block optimizer work summed across all Monarch legs and layers. -/
def blocks (f : ℕ → ℕ) := 2 * x.L * (x.a * f x.b + x.b * f x.a)

/-- Peak dynamic activation and reverse-replay scratch slots for `Chord`. -/
def chordCache :=
  x.plan + max x.table
    (max x.headLive (2 * x.t + 4 * x.m * x.h + x.p * x.lanes + x.plan))

/-- Complete scalar ledger for the `Chord` reversible architecture with `LegOpt`. -/
def chord : Ledger where
  cost := x.headCost + x.L * (2 * x.chordF + x.chordB) +
    (15 * x.chordP + 8 + x.blocks solve)
  refresh := x.blocks refreshBlock
  params := x.chordP
  peak := 2 * x.chordP + (2 * x.chordP + 2 * x.L * x.chordW) + 2 * x.m + x.chordCache
  fold := x.t

end Shape

open Shape

/-- The grid fixes head dimension, vocabulary, chunk size and bucket count. -/
def grid (p d L a b K : ℕ) : Shape :=
  ⟨p, d, L, 1, d / 64, 4 * d, a, b, 32768, 128, 128, K⟩

/-- Production grid instance with cyclic hit count `2^p - min(32768, 2^p / 2)`. -/
def production (p d L a b : ℕ) : Shape :=
  grid p d L a b (2 ^ p - min 32768 (2 ^ p / 2))

theorem dense_positive (x : Shape) (r : Mode) (hm : 0 < x.m) (hd : 0 < x.d) (hl : 0 < x.L) :
    0 < (x.dense r).cost ∧ 0 < (x.dense r).peak ∧ 0 < (x.dense r).fold := by
  have ht : 0 < x.t := Nat.mul_pos hm hd
  have htape : 0 < x.tape r.streamed := by unfold tape; positivity
  have hhead : 0 < x.headCost := by unfold headCost; positivity
  simp only [dense]
  refine ⟨by positivity, by positivity, ?_⟩
  split <;> positivity

theorem chord_positive (x : Shape) (hm : 0 < x.m) (hd : 0 < x.d) (hl : 0 < x.L)
    (ha : 0 < x.a) (hb : 0 < x.b) :
    0 < x.chord.cost ∧ 0 < x.chord.peak ∧ 0 < x.chord.fold ∧ 0 < x.chord.refresh := by
  simp only [chord, t, blocks, refreshBlock]
  exact ⟨by positivity, by positivity, by positivity, by positivity⟩

theorem dense_cost_order (x : Shape) :
    (x.dense .gd).cost < (x.dense .material).cost ∧
    (x.dense .material).cost ≤ (x.dense .stream).cost ∧
    (x.dense .stream).cost = (x.dense .material).cost + x.L * x.rebuild ∧
    (x.dense .checkpoint).cost = (x.dense .stream).cost + x.L * x.denseF := by
  simp [dense, Mode.streamed]
  omega

theorem stream_peak_le (x : Shape) (hb : 0 < x.batch) (hd : 0 < x.d)
    (hf : 2 * x.d ≤ x.ff) (he : 2 * x.m * x.heads ≤ x.scores) :
    (x.dense .stream).peak ≤ (x.dense .material).peak := by
  have hn : x.n ≤ x.m := Nat.le_mul_of_pos_left _ hb
  have ht : x.m ≤ x.t := Nat.le_mul_of_pos_right _ hd
  have hs : x.scratch true ≤ x.scratch false := by
    have h := Nat.mul_le_mul_left x.m hf
    rw [mul_left_comm, ← t] at h
    simp only [scratch, Nat.mul_add, mul_one, ↓reduceIte, Bool.false_eq_true]
    rw [← t]
    omega
  have htp : x.tape true ≤ x.tape false := Nat.add_le_add_left he _
  simp only [dense, denseCache, Mode.streamed, reduceCtorEq, ↓reduceIte]
  gcongr

theorem checkpoint_fold_ratio (x : Shape) (ht : 0 < x.t) :
    (x.dense .checkpoint).fold = x.L ^ 2 * x.chord.fold ∧
    (x.dense .checkpoint).fold / x.chord.fold = x.L ^ 2 := by
  change x.L ^ 2 * x.t = x.L ^ 2 * x.t ∧ x.L ^ 2 * x.t / x.t = x.L ^ 2
  exact ⟨rfl, Nat.mul_div_cancel _ ht⟩

theorem chord_hit_monotone (x : Shape) (i j : ℕ) (hij : i ≤ j) :
    ({ x with hits := i } : Shape).chord.cost ≤ ({ x with hits := j } : Shape).chord.cost ∧
    ({ x with hits := i } : Shape).chord.peak = ({ x with hits := j } : Shape).chord.peak := by
  refine ⟨?_, rfl⟩
  have h : ({ x with hits := i } : Shape).validHits ≤ ({ x with hits := j } : Shape).validHits := by
    change (if x.c = 0 then 0 else i) ≤ (if x.c = 0 then 0 else j)
    split <;> omega
  simp only [chord, chordF, chordB]
  gcongr <;> rfl

theorem complete_periods (x : Ledger) (τ r : ℕ) (hτ : 0 < τ) :
    x.run τ (r * τ) = r * x.period τ := by
  have hd : (r * τ + τ - 1) / τ = r := by
    rw [Nat.add_sub_assoc hτ, Nat.add_comm, Nat.add_mul_div_right _ _ hτ,
      Nat.div_eq_of_lt (show τ - 1 < τ by omega), zero_add]
  unfold Ledger.run Ledger.period
  rw [hd]
  ring

/-! ## Finite budgets and censored observations -/

theorem joint_iff_nat (cd ca md ma td ta z : ℕ) (ha : 0 < ca) (hm : 0 < ma) (ht : 0 < ta) :
    z ≤ min (md / ma) (cd * td / (ca * ta)) ↔
      z * ma ≤ md ∧ z * ca * ta ≤ cd * td := by
  rw [le_min_iff, Nat.le_div_iff_mul_le hm, Nat.le_div_iff_mul_le (Nat.mul_pos ha ht),
    mul_assoc z ca ta]

theorem joint_iff (cd ca md ma td ta z : ℝ) (ha : 0 < ca) (hm : 0 < ma) (ht : 0 < ta) :
    z ≤ min (md / ma) (cd / ca * (td / ta)) ↔
      z * ma ≤ md ∧ z * ca * ta ≤ cd * td := by
  rw [le_min_iff, div_mul_div_comm, le_div_iff₀ hm, le_div_iff₀ (mul_pos ha ht), mul_assoc z]

/-- A censored observation or a time zero cannot certify a point estimate. -/
noncomputable def trainRatio (cd ca : ℝ) : Option ℕ → Option ℕ → Option ℝ
  | some (td + 1), some (ta + 1) => some (cd / ca * ((td + 1 : ℕ) / (ta + 1 : ℕ) : ℝ))
  | _, _ => none

theorem trainRatio_spec (cd ca r : ℝ) (D A : Option ℕ) :
    trainRatio cd ca D A = some r ↔
      ∃ td ta : ℕ, D = some td ∧ A = some ta ∧ 0 < td ∧ 0 < ta ∧
        cd / ca * (td / ta : ℝ) = r := by
  cases D with
  | none => simp [trainRatio]
  | some td =>
    cases A with
    | none => cases td <;> simp [trainRatio]
    | some ta => cases td <;> cases ta <;> simp [trainRatio]

/-- Right-censored observation of a hitting time `t` against horizon `cap`. -/
def observe (cap t : ℕ) : Option ℕ := if t ≤ cap then some t else none

/-- Among finite completions, the smallest compatible baseline time is cap + 1. -/
theorem censored_lower_bound (cd ca : ℝ) (cap ta : ℕ) (hd : 0 < cd) (ha : 0 < ca)
    (ht : 0 < ta) :
    observe cap (cap + 1) = none ∧
    ∀ td : ℕ, observe cap td = none →
      cd / ca * (cap / ta : ℝ) < cd / ca * ((cap + 1 : ℕ) / ta : ℝ) ∧
      cd / ca * ((cap + 1 : ℕ) / ta : ℝ) ≤ cd / ca * (td / ta : ℝ) := by
  refine ⟨by simp [observe], ?_⟩
  intro td hc
  have h : cap + 1 ≤ td := by
    by_contra! he
    simp [observe, show td ≤ cap by omega] at hc
  have hta : (0 : ℝ) < ta := by exact_mod_cast ht
  constructor
  · gcongr
    omega
  · gcongr

theorem hardware_threshold (cd ca td ta vd va z : ℝ) (hd : 0 < cd) (ha : 0 < ca)
    (htd : 0 < td) (hta : 0 < ta) (hvd : 0 < vd) (hva : 0 < va) :
    (cd * td / vd) / (ca * ta / va) = va / vd * (cd / ca * (td / ta)) ∧
    (z ≤ (cd * td / vd) / (ca * ta / va) ↔ z / (cd / ca * (td / ta)) ≤ va / vd) := by
  have h : (cd * td / vd) / (ca * ta / va) = va / vd * (cd / ca * (td / ta)) := by
    field_simp
  exact ⟨h, by rw [h, div_le_iff₀ (by positivity)]⟩

theorem uncovered_obstruction (cd ca vd ud ua rt z : ℝ) (hca : 0 ≤ ca) (hz : 0 < z)
    (hua : 0 < ua) (h : rt * (cd / vd + ud) / z < ua) :
    ∀ va : ℝ, 0 < va → rt * (cd / vd + ud) / (ca / va + ua) < z := by
  intro va hv
  rw [div_lt_iff₀ (by positivity)]
  have h₁ := (div_lt_iff₀ hz).mp h
  nlinarith [mul_nonneg hz.le (div_nonneg hca hv.le)]

/-- The hypothesis must bound the error of the entire update direction. -/
theorem contraction_floor (r : ℕ → ℝ) (ρ ε : ℝ) (h₀ : 0 ≤ ρ) (h₁ : ρ < 1)
    (h : ∀ i, r (i + 1) ≤ ρ * r i + ε) (t : ℕ) :
    r t ≤ ε / (1 - ρ) + ρ ^ t * (r 0 - ε / (1 - ρ)) := by
  have he := div_mul_cancel₀ ε (sub_pos.mpr h₁).ne'
  induction t with
  | zero => simp
  | succ t ih =>
    rw [pow_succ]
    linarith [h t, mul_le_mul_of_nonneg_left ih h₀]

/-! ## Chain communication and production witnesses -/

/-- Number of followers at or beyond cut j whose source lies strictly before j. -/
def followers (N J j : ℕ) := min N (j + J - 1) - max J j

/-- Shard width w, P shards, cycle length J, with one summary per interface. -/
def requests (P w J : ℕ) :=
  ∑ i ∈ range (P - 1), (1 + followers (P * w) J ((i + 1) * w))

/-- Sequence-parallel inter-shard word traffic for a dense Transformer over a `P`-shard chain. -/
def denseSeq (P w d L : ℕ) :=
  6 * d * L * ∑ i ∈ range (P - 1), (i + 1) * w

/-- Sequence-parallel inter-shard word traffic for `Chord` over a `P`-shard chain. -/
def chordSeq (P w J d L : ℕ) := 3 * L * (d / 4) * requests P w J

/-- Total chain communication words `(dense, chord)` including parameter synchronization. -/
def chainWords (P w J d L pd pa : ℕ) :=
  (denseSeq P w d L + 2 * (P - 1) * pd,
   chordSeq P w J d L + 2 * (P * w) * (P - 1) + 2 * (P - 1) * pa)

theorem chain_ratio (P w J g L pd pa : ℕ) (hp : 1 ≤ P) :
    denseSeq P w (4 * g) L * requests P w J =
      4 * (P * w) * (P - 1) * chordSeq P w J (4 * g) L ∧
    chainWords P w J (4 * g) L pd pa =
      ((P - 1) * (12 * g * L * (P * w) + 2 * pd),
       3 * L * g * requests P w J + 2 * (P - 1) * (P * w + pa)) := by
  have hs : 2 * (∑ i ∈ range (P - 1), (i + 1) * w) = P * w * (P - 1) := by
    rw [← sum_mul, sum_add_distrib, sum_const, card_range, smul_eq_mul, mul_one,
      ← mul_assoc, mul_add]
    have h := twice_prefix (P - 1)
    rw [show 2 * (∑ i ∈ range (P - 1), i) + 2 * (P - 1) = P * (P - 1) by
      calc
        _ = ((P - 1) + 1) * (P - 1) := by linarith
        _ = _ := by rw [Nat.sub_add_cancel hp]]
    ring
  have hd : denseSeq P w (4 * g) L = 12 * g * L * (P * w * (P - 1)) := by
    rw [← hs, denseSeq]
    ring
  simp only [chainWords, hd, chordSeq, Nat.mul_div_cancel_left _ (by decide : 0 < 4),
    Prod.mk.injEq]
  exact ⟨by ring, by ring, by ring⟩

theorem short_cycle_requests (P w J : ℕ) (hj : 0 < J) (hw : J ≤ w) :
    requests P w J = (P - 1) * J := by
  have h (i : ℕ) (hi : i ∈ range (P - 1)) :
      1 + followers (P * w) J ((i + 1) * w) = J := by
    rw [mem_range] at hi
    have h₁ : w ≤ (i + 1) * w := Nat.le_mul_of_pos_left _ (by omega)
    have h₂ := Nat.mul_le_mul_right w (show i + 1 + 1 ≤ P by omega)
    rw [Nat.succ_mul] at h₂
    unfold followers
    omega
  rw [requests, sum_congr rfl h, sum_const, card_range, smul_eq_mul]

theorem million_link_ratio (g L : ℕ) (hg : 0 < g) (hl : 0 < L) :
    0 < chordSeq 8 131072 32768 (4 * g) L ∧
    denseSeq 8 131072 (4 * g) L = 128 * chordSeq 8 131072 32768 (4 * g) L := by
  have h := (chain_ratio 8 131072 32768 g L 0 0 (by decide)).1
  rw [short_cycle_requests _ _ _ (by decide) (by decide)] at h
  constructor
  · rw [chordSeq, short_cycle_requests _ _ _ (by decide) (by decide),
        Nat.mul_div_cancel_left _ (by decide : 0 < 4)]
    positivity
  · omega

/-- Equal-step test over one full four-step refresh period. -/
def clears (x : Shape) (r : Mode) (z : ℕ) : Prop :=
  z * x.chord.period 4 ≤ 4 * (x.dense r).cost ∧ z * x.chord.peak ≤ (x.dense r).peak

theorem grid_4k_8192 :
    let x := production 12 8192 80 64 64
    clears x .stream 100 ∧
    93695 * x.chord.peak < 1000 * (x.dense .checkpoint).peak ∧
    1000 * (x.dense .checkpoint).peak < 93705 * x.chord.peak ∧
    (x.dense .checkpoint).peak < 100 * x.chord.peak := by
  intro x
  have periodCost : x.chord.period 4 = 37658534363176 := by unfold x; decide
  have chordPeak : x.chord.peak = 2807341056 := by unfold x; decide
  have streamCost : (x.dense .stream).cost = 1669425251917834 := by unfold x; decide
  have streamPeak : (x.dense .stream).peak = 286980186112 := by unfold x; decide
  have checkpointPeak : (x.dense .checkpoint).peak = 263039500288 := by unfold x; decide
  norm_num [clears, periodCost, chordPeak, streamCost, streamPeak,
    checkpointPeak]

theorem grid_1m_4096 :
    let x := production 20 4096 48 32 64
    clears x .material 1000 ∧ clears x .stream 100 ∧
    2051 * x.chord.period 4 ≤ 4 * (x.dense .checkpoint).cost ∧
    1688 * x.chord.peak < 100 * (x.dense .checkpoint).peak ∧
    100 * (x.dense .checkpoint).peak < 1689 * x.chord.peak ∧
    (x.dense .checkpoint).peak < 100 * x.chord.peak := by
  intro x
  have periodCost : x.chord.period 4 = 4027932566466600 := by unfold x; decide
  have chordPeak : x.chord.peak = 18384048128 := by unfold x; decide
  have materialCost : (x.dense .material).cost = 1378956498251153418 := by unfold x; decide
  have materialPeak : (x.dense .material).peak = 1690978657763328 := by unfold x; decide
  have streamCost : (x.dense .stream).cost = 1603573743877750794 := by unfold x; decide
  have streamPeak : (x.dense .stream).peak = 2133629337600 := by unfold x; decide
  have checkpointCost : (x.dense .checkpoint).cost = 2066321505095647242 := by unfold x; decide
  have checkpointPeak : (x.dense .checkpoint).peak = 310451372032 := by unfold x; decide
  norm_num [clears, periodCost, chordPeak, materialCost, materialPeak,
    streamCost, streamPeak, checkpointCost, checkpointPeak]

theorem grid_1m_8192 :
    let x := production 20 8192 80 64 64
    clears x .material 1000 ∧ clears x .stream 100 ∧
    2300 * x.chord.period 4 ≤ 4 * (x.dense .stream).cost ∧
    2976 * x.chord.period 4 ≤ 4 * (x.dense .checkpoint).cost ∧
    29055 * x.chord.peak < 1000 * (x.dense .checkpoint).peak ∧
    1000 * (x.dense .checkpoint).peak < 29060 * x.chord.peak ∧
    (x.dense .checkpoint).peak < 100 * x.chord.peak := by
  intro x
  have periodCost : x.chord.period 4 = 9618531547856936 := by unfold x; decide
  have chordPeak : x.chord.peak = 37037056000 := by unfold x; decide
  have materialCost : (x.dense .material).cost = 4798056222522343434 := by unfold x; decide
  have materialPeak : (x.dense .material).peak = 5636688410836992 := by unfold x; decide
  have streamCost : (x.dense .stream).cost = 5546780374611001354 := by unfold x; decide
  have streamPeak : (x.dense .stream).peak = 7204982751232 := by unfold x; decide
  have checkpointCost : (x.dense .checkpoint).cost = 7156826905743458314 := by unfold x; decide
  have checkpointPeak : (x.dense .checkpoint).peak = 1076167180288 := by unfold x; decide
  norm_num [clears, periodCost, chordPeak, materialCost, materialPeak,
    streamCost, streamPeak, checkpointCost, checkpointPeak]

/-! ## Uniform bounds before taking powers of width

The constants cover all vocabulary and bucket sizes up to those of the grid.
The chunk size and refresh period may be arbitrary positive integers. -/

/-- Admissibility conditions for uniform balanced-Monarch asymptotic ledger bounds. -/
structure Balanced (x : Shape) : Prop where
  batch : x.batch = 1
  width : 0 < x.d
  depth : 0 < x.L
  heads : x.d = 64 * x.heads
  ff : x.ff = 4 * x.d
  square : x.d = 2 * x.a ^ 2
  legs : x.b = x.a
  vocab : x.vocab ≤ 32768
  chunk : 0 < x.chunk
  buckets : x.buckets ≤ 128
  hits : x.hits ≤ x.n

/-- Integer two-sided bounds, with denominators cleared. -/
def Band (value lead : ℕ) : Prop := lead ≤ 128 * value ∧ value ≤ 3000000 * lead

variable {x : Shape}

private theorem n_pos (x : Shape) : 0 < x.n := by unfold n; positivity

private theorem Balanced.tokens (hx : Balanced x) : x.m = x.n := by
  rw [m, hx.batch, one_mul]

private theorem Balanced.half (hx : Balanced x) : 2 * x.h = x.d := by
  rw [h, hx.square, Nat.mul_div_cancel_left _ (by decide : 0 < 2)]

private theorem Balanced.leg_pos (hx : Balanced x) : 0 < x.a := by
  have h := hx.width
  rw [hx.square] at h
  by_contra! he
  simp [Nat.eq_zero_of_le_zero he] at h

private theorem Balanced.dk (hx : Balanced x) : x.d / x.heads = 64 := by
  have h := hx.heads
  have hd := hx.width
  rw [h, Nat.mul_div_cancel _ (by omega : 0 < x.heads)]

private theorem Balanced.head_bounds (hx : Balanced x) :
    x.headCost ≤ 500000 * (x.n * x.d) ∧ x.headLive ≤ 33000 * (x.n * x.d) := by
  have hn := n_pos x
  have hd := hx.width
  have ht := Nat.le_mul_of_pos_right x.n hd
  have hq : (x.n + x.chunk - 1) / x.chunk ≤ x.n := by
    apply Nat.le_of_lt_succ
    rw [Nat.div_lt_iff_lt_mul hx.chunk, Nat.succ_mul]
    have := Nat.le_mul_of_pos_right x.n hx.chunk
    omega
  simp only [headCost, headLive, t, hx.tokens]
  constructor
  · calc
      _ ≤ x.n * (6 * 32768 * x.d + 6 * 32768 + 10 + 9 * x.d) + x.n * x.d * 32768 + 2 := by
        have := hx.vocab
        gcongr
      _ ≤ _ := by linarith only [ht, hn]
  · have he := Nat.mul_le_mul (min_le_right x.chunk x.n) hx.vocab
    omega

private theorem Balanced.dense_weight (hx : Balanced x) : x.denseW = 12 * x.d ^ 2 := by
  rw [denseW, hx.ff]
  ring

private theorem Balanced.dense_bank (hx : Balanced x) :
    x.L * x.d ^ 2 ≤ x.denseP ∧ x.denseP ≤ 66000 * (x.L * x.d ^ 2) := by
  have hd := hx.width
  have h₁ : x.heads ≤ x.d := by have := hx.heads; omega
  have h₂ : x.d ≤ x.d ^ 2 := by rw [sq]; exact Nat.le_mul_of_pos_right _ hd
  have hp := Nat.mul_le_mul_left x.L (Nat.mul_le_mul (h₁.trans h₂) hx.buckets)
  have hv := Nat.mul_le_mul_right x.d hx.vocab
  have hl := h₂.trans (Nat.le_mul_of_pos_left _ hx.depth)
  rw [denseP, hx.dense_weight]
  constructor
  · rw [mul_add, mul_left_comm x.L 12]
    omega
  · linarith only [hp, hv, hl]

private theorem Balanced.score_bounds (hx : Balanced x) :
    x.n ^ 2 * x.d ≤ 128 * x.scores ∧ x.scores ≤ x.n ^ 2 * x.d := by
  have hn : x.n ≤ x.n ^ 2 := by rw [sq]; exact Nat.le_mul_of_pos_right _ (n_pos x)
  have hlo : x.n ^ 2 ≤ 2 * (x.n * (x.n + 1) / 2) := by
    rw [mul_add, mul_one, ← sq]
    have := n_pos x
    omega
  have hup : x.n * (x.n + 1) / 2 ≤ x.n ^ 2 := by
    rw [mul_add, mul_one, ← sq]
    omega
  rw [scores, hx.batch, one_mul]
  constructor
  · rw [hx.heads]
    linarith only [Nat.mul_le_mul_left x.heads hlo]
  · rw [mul_comm]
    exact Nat.mul_le_mul hup (by have := hx.heads; omega)

private theorem Balanced.dense_arithmetic (hx : Balanced x) :
    max (x.n * x.d ^ 2) (x.n ^ 2 * x.d) ≤ x.denseF ∧
    2 * x.denseF + x.denseB + x.rebuild ≤ 2000 * max (x.n * x.d ^ 2) (x.n ^ 2 * x.d) := by
  have hd := hx.width
  have ht := Nat.le_mul_of_pos_right x.n hd
  have h₂ : x.n * x.d ≤ x.n * x.d ^ 2 := by
    rw [sq]
    exact Nat.mul_le_mul_left _ (Nat.le_mul_of_pos_right _ hd)
  have hh := Nat.mul_le_mul_left x.n (show x.heads ≤ x.d by have := hx.heads; omega)
  obtain ⟨hs, he⟩ := hx.score_bounds
  simp only [denseF, denseB, rebuild, hx.dense_weight, hx.dk, t, hx.tokens, hx.ff]
  constructor
  · rw [max_le_iff]
    constructor <;> linarith only [hs, ht, h₂, Nat.zero_le (x.n * x.heads), Nat.zero_le x.scores]
  · linarith only [ht, h₂, hh, he, le_max_left (x.n * x.d ^ 2) (x.n ^ 2 * x.d),
      le_max_right (x.n * x.d ^ 2) (x.n ^ 2 * x.d)]

private theorem dense_cost_sandwich (x : Shape) (r : Mode) :
    x.L * x.denseF ≤ (x.dense r).cost ∧
    (x.dense r).cost ≤ x.headCost + x.L * (2 * x.denseF + x.denseB + x.rebuild) +
      15 * x.denseP + 8 := by
  cases r <;> simp only [dense, Mode.streamed, ↓reduceIte, reduceCtorEq, Bool.false_eq_true,
    mul_add, mul_left_comm x.L 2] <;> omega

theorem dense_step_bounds (hx : Balanced x) (r : Mode) :
    Band (x.dense r).cost (x.L * max (x.n * x.d ^ 2) (x.n ^ 2 * x.d)) := by
  obtain ⟨hf, hb⟩ := hx.dense_arithmetic
  obtain ⟨hlo, hup⟩ := dense_cost_sandwich x r
  have hn := n_pos x
  have hd := hx.width
  have hl := hx.depth
  let y := max (x.n * x.d ^ 2) (x.n ^ 2 * x.d)
  have h₁ : x.d ^ 2 ≤ y := (Nat.le_mul_of_pos_left _ hn).trans (le_max_left _ _)
  have h₂ : x.n * x.d ≤ y := by
    apply le_trans _ (le_max_left _ _)
    rw [sq]
    exact Nat.mul_le_mul_left _ (Nat.le_mul_of_pos_right _ hd)
  have h₃ : x.n * x.d ≤ x.L * y := h₂.trans (Nat.le_mul_of_pos_left _ hl)
  have hp := hx.dense_bank.2.trans (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left x.L h₁))
  have hh := hx.head_bounds.1.trans (Nat.mul_le_mul_left _ h₃)
  have ht : 0 < x.n * x.d := Nat.mul_pos hn hd
  constructor
  · exact ((Nat.mul_le_mul_left x.L hf).trans hlo).trans (Nat.le_mul_of_pos_left _ (by decide))
  · have h := Nat.mul_le_mul_left x.L hb
    rw [mul_left_comm x.L 2000] at h
    change (x.dense r).cost ≤ 3000000 * (x.L * y)
    change x.L * _ ≤ 2000 * (x.L * y) at h
    omega

/-- Leading asymptotic scale of a single dense activation tape (`N*d` streamed, `N^2*d` materialized). -/
def tapeScale (x : Shape) (stream : Bool) := if stream then x.n * x.d else x.n ^ 2 * x.d

private theorem Balanced.tape_bounds (hx : Balanced x) (s : Bool) :
    x.n * x.d ≤ tapeScale x s ∧ tapeScale x s ≤ 128 * x.tape s ∧
    x.tape s ≤ 14 * tapeScale x s := by
  have ht := Nat.le_mul_of_pos_right x.n hx.width
  have hh := Nat.mul_le_mul_left x.n (show x.heads ≤ x.d by have := hx.heads; omega)
  have hn := Nat.mul_le_mul_right x.d (Nat.le_self_pow (by decide : 2 ≠ 0) x.n)
  obtain ⟨hl, hu⟩ := hx.score_bounds
  cases s <;> simp only [tapeScale, tape, hx.tokens, hx.ff, Bool.false_eq_true, ↓reduceIte] <;>
    constructor
  · exact hn
  · constructor <;> linarith only [ht, hn, hl, hu]
  · exact le_rfl
  · constructor <;> linarith only [ht, hh, Nat.zero_le (x.n * x.heads)]

private theorem Balanced.scratch_bound (hx : Balanced x) (s : Bool) :
    x.scratch s ≤ 7 * (x.n * x.d) := by
  have ht := Nat.le_mul_of_pos_right x.n hx.width
  rw [scratch, t, hx.tokens, hx.ff, mul_left_comm x.n 4]
  split <;> omega

private theorem Balanced.cache_bounds (hx : Balanced x) (r : Mode) :
    x.L * tapeScale x r.streamed ≤ 128 * x.denseCache r ∧
    x.denseCache r ≤ 34000 * (x.L * tapeScale x r.streamed) := by
  obtain ⟨ht, htape, hhi⟩ := hx.tape_bounds r.streamed
  have h₁ := Nat.mul_le_mul_left x.L htape
  have h₂ := Nat.mul_le_mul_left x.L hhi
  rw [mul_left_comm x.L 128] at h₁
  rw [mul_left_comm x.L 14] at h₂
  have hh := hx.head_bounds.2
  have hs := hx.scratch_bound r.streamed
  have h₃ := ht.trans (Nat.le_mul_of_pos_left _ hx.depth)
  rw [denseCache]
  split
  next h =>
    subst r
    have hl := Nat.mul_le_mul_right (x.n * x.d) (Nat.sub_le x.L 1)
    simp only [Mode.streamed, tapeScale, ↓reduceIte, t, hx.tokens] at hhi h₃ hs ⊢
    omega
  next => omega

theorem dense_peak_bounds (hx : Balanced x) (r : Mode) :
    Band (x.dense r).peak (x.L * max (x.d ^ 2) (tapeScale x r.streamed)) := by
  obtain ⟨hp, hp'⟩ := hx.dense_bank
  obtain ⟨hc, hc'⟩ := hx.cache_bounds r
  have hn := (Nat.le_mul_of_pos_right x.n hx.width).trans
    (((hx.tape_bounds r.streamed).1).trans (Nat.le_mul_of_pos_left _ hx.depth))
  rw [Band, mul_max_of_nonneg _ _ (Nat.zero_le x.L)]
  simp only [dense, hx.tokens]
  split <;> omega

private theorem Balanced.chord_weight (hx : Balanced x) : x.chordW = 2 * (x.d * x.a) := by
  rw [chordW, hx.legs, hx.half]
  ring

private theorem Balanced.chord_bank (hx : Balanced x) :
    x.L * (x.d * x.a) ≤ x.chordP ∧ x.chordP ≤ 140000 * (x.L * (x.d * x.a)) := by
  have hd := hx.width
  have ha := hx.leg_pos
  have h₁ := Nat.le_mul_of_pos_right x.d ha
  have h₂ : x.lanes ≤ x.d * x.a :=
    (Nat.sub_le _ _).trans ((Nat.div_le_self x.d 2).trans h₁)
  have h₃ : x.table ≤ 32768 := by
    have := hx.vocab
    unfold table
    split <;> omega
  have h₄ : 0 < x.d * x.a := Nat.mul_pos hd ha
  have h₅ := h₁.trans (Nat.le_mul_of_pos_left _ hx.depth)
  have h₆ : x.chordW + 2 * x.lanes + 2 * x.table ≤ 66000 * (x.d * x.a) := by
    rw [hx.chord_weight]
    omega
  have h₇ := Nat.mul_le_mul_left x.L h₆
  rw [mul_left_comm x.L 66000] at h₇
  have hv := Nat.mul_le_mul_right x.d hx.vocab
  rw [chordP]
  constructor
  · rw [hx.chord_weight, mul_add, mul_add, mul_left_comm x.L 2]
    omega
  · rw [mul_assoc 2]
    omega

private theorem Balanced.chord_cache (hx : Balanced x) :
    x.n * x.d ≤ x.chordCache ∧ x.chordCache ≤ 34000 * (x.n * x.d) := by
  have hn := n_pos x
  have hd := hx.width
  have ht := Nat.le_mul_of_pos_right x.n hd
  have hh := hx.head_bounds.2
  have hp : x.p ≤ x.n := Nat.lt_two_pow_self.le
  have hq := Nat.div_le_self x.d 2
  have hs := Nat.mul_le_mul hp ((Nat.sub_le x.h x.c).trans hq)
  have hw := Nat.mul_le_mul_left x.n hq
  have h₁ : x.table ≤ 32768 := by
    have := hx.vocab
    unfold table
    split <;> omega
  have h₂ : x.plan ≤ x.n := by rw [plan, hx.tokens]; split <;> omega
  rw [chordCache, t, hx.tokens, mul_assoc 4]
  change x.p * x.lanes ≤ _ at hs
  change x.n * x.h ≤ _ at hw
  omega

theorem chord_peak_bounds (hx : Balanced x) :
    Band x.chord.peak (max (x.L * (x.d * x.a)) (x.n * x.d)) := by
  obtain ⟨hp, hp'⟩ := hx.chord_bank
  obtain ⟨hc, hc'⟩ := hx.chord_cache
  have ht := Nat.le_mul_of_pos_right x.n hx.width
  simp only [Band, chord, hx.tokens, hx.chord_weight, mul_assoc 2 x.L, mul_left_comm x.L 2]
  omega

private theorem block_bounds (k : ℕ) (hk : 0 < k) :
    k ^ 3 ≤ solve k ∧ solve k ≤ 7 * k ^ 3 ∧ refreshBlock k ≤ 12 * k ^ 3 := by
  have h₂ := Nat.le_self_pow (by decide : 2 ≠ 0) k
  have h₃ := Nat.pow_le_pow_right hk (by decide : 2 ≤ 3)
  have h₄ := Nat.div_le_self (k * (k + 1)) 2
  have h₅ := (Nat.div_le_self ((k - 1) * k * (k + 1)) 3).trans
    (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (Nat.sub_le k 1)))
  rw [solve, refreshBlock]
  refine ⟨by omega, by omega, ?_⟩
  linarith only [h₂, h₃, h₄, h₅, hk]

private theorem Balanced.leg_work (hx : Balanced x) :
    x.L * x.d ^ 2 ≤ x.blocks solve ∧ x.blocks solve ≤ 7 * (x.L * x.d ^ 2) ∧
    x.blocks refreshBlock ≤ 12 * (x.L * x.d ^ 2) := by
  obtain ⟨ha, hb, hc⟩ := block_bounds x.a hx.leg_pos
  simp only [blocks, hx.legs, hx.square]
  refine ⟨?_, ?_, ?_⟩
  · linarith only [Nat.mul_le_mul_left (x.L * x.a) ha]
  · linarith only [Nat.mul_le_mul_left (x.L * x.a) hb]
  · linarith only [Nat.mul_le_mul_left (x.L * x.a) hc]

private theorem Balanced.chord_arithmetic (hx : Balanced x) :
    x.n * (x.d * x.a) ≤ 2 * x.chordF + x.chordB ∧
    2 * x.chordF + x.chordB ≤ 100 * (x.n * (x.d * x.a)) := by
  have hn := n_pos x
  have hd := hx.width
  have hp : x.p ≤ x.n := Nat.lt_two_pow_self.le
  have he : x.links ≤ 2 * x.n := by
    rw [links, hx.batch, one_mul, dyadic_edges, n]
    omega
  have hk : x.validHits ≤ x.n := by
    rw [validHits]
    split
    · exact Nat.zero_le _
    · exact hx.hits
  have hh : x.h ≤ x.d := Nat.div_le_self _ _
  have hs : x.lanes ≤ x.d := (Nat.sub_le _ _).trans hh
  have hc : x.c ≤ x.d := (Nat.div_le_self _ _).trans hh
  have hf := Nat.mul_le_mul hs
    (show x.p + 2 + x.n + 2 * x.links ≤ 8 * x.n by omega)
  have hb := Nat.mul_le_mul hs
    (show 2 * x.links + 4 * x.n + 2 * (x.n - x.batch) + 3 ≤ 13 * x.n by omega)
  have hf' := Nat.mul_le_mul hk (show 4 + x.c ≤ 5 * x.d by omega)
  have hb' := Nat.mul_le_mul hk (show 4 * x.c + 5 ≤ 9 * x.d by omega)
  have ht := Nat.mul_le_mul_left x.n (Nat.le_mul_of_pos_right x.d hx.leg_pos)
  constructor
  · rw [chordF, hx.tokens, hx.chord_weight, mul_assoc 2 x.n, mul_left_comm x.n 2]
    omega
  · simp only [chordF, chordB, hx.tokens, hx.chord_weight]
    linarith only [hf, hb, hf', hb', ht, Nat.mul_le_mul_left x.n hh, Nat.zero_le (x.n * x.d)]

private theorem Balanced.normal_step (hx : Balanced x) :
    x.L * max (x.n * (x.d * x.a)) (x.d ^ 2) ≤ x.chord.cost ∧
    x.chord.cost ≤ 2900000 * (x.L * max (x.n * (x.d * x.a)) (x.d ^ 2)) := by
  let y := max (x.n * (x.d * x.a)) (x.d ^ 2)
  have hn := n_pos x
  have hd := hx.width
  have h₁ : x.n * (x.d * x.a) ≤ y := le_max_left _ _
  have h₂ : x.d ^ 2 ≤ y := le_max_right _ _
  have h₃ := Nat.mul_le_mul_left x.L h₁
  have h₄ := Nat.mul_le_mul_left x.L h₂
  have h₅ := (Nat.mul_le_mul_left x.n (Nat.le_mul_of_pos_right x.d hx.leg_pos)).trans
    (h₁.trans (Nat.le_mul_of_pos_left _ hx.depth))
  have h₆ := Nat.mul_le_mul_left x.L ((Nat.le_mul_of_pos_left _ hn).trans h₁)
  have ht := Nat.mul_pos hn hd
  have hp := hx.chord_bank.2
  have hh := hx.head_bounds.1
  obtain ⟨hf, hb⟩ := hx.chord_arithmetic
  have hl := Nat.mul_le_mul_left x.L hf
  have hu := Nat.mul_le_mul_left x.L hb
  rw [mul_left_comm x.L 100] at hu
  obtain ⟨ha, hs, _⟩ := hx.leg_work
  rw [chord]
  dsimp only
  constructor
  · rw [mul_max_of_nonneg _ _ (Nat.zero_le x.L)]
    omega
  · change _ ≤ 2900000 * (x.L * y)
    omega

theorem chord_step_bounds (hx : Balanced x) (τ : ℕ) (hτ : 0 < τ) :
    Band (x.chord.period τ) (τ * (x.L * max (x.n * (x.d * x.a)) (x.d ^ 2))) := by
  obtain ⟨hl, hu⟩ := hx.normal_step
  have h₁ := Nat.mul_le_mul_left τ hl
  have h₂ := Nat.mul_le_mul_left τ hu
  rw [mul_left_comm τ 2900000] at h₂
  have h₃ : x.chord.refresh ≤ 12 * (x.L * x.d ^ 2) := hx.leg_work.2.2
  have h₄ := (Nat.mul_le_mul_left x.L (le_max_right (x.n * (x.d * x.a)) (x.d ^ 2))).trans
    (Nat.le_mul_of_pos_left _ hτ)
  unfold Band Ledger.period
  omega

/-! ## The exponent table

Indices ν and ℓ below are doubled exponents. Squaring keeps half powers integral.
The factor two allows an odd power of two in d even at a half-integral index. -/

/-- Two-sided squared-power comparison `v^2 ≤ d^e ≤ k * v^2` avoiding fractional exponents. -/
def Within (d e v k : ℕ) : Prop := v ^ 2 ≤ d ^ e ∧ d ^ e ≤ k * v ^ 2

/-- Uniform two-sided scaling envelope for `v` relative to `steps * d^(e/2)`. -/
def Growth (d e v steps : ℕ) : Prop :=
  steps ^ 2 * d ^ e ≤ 131072 * v ^ 2 ∧ v ^ 2 ≤ 3000000 ^ 2 * (steps ^ 2 * d ^ e)

private theorem Within.mul {d e f v w k j : ℕ} (hv : Within d e v k) (hw : Within d f w j) :
    Within d (e + f) (v * w) (k * j) := by
  rw [Within, pow_add, mul_pow, mul_mul_mul_comm k j]
  exact ⟨Nat.mul_le_mul hv.1 hw.1, Nat.mul_le_mul hv.2 hw.2⟩

private theorem Within.sup {d e f v w k j : ℕ} (hd : 0 < d)
    (hv : Within d e v k) (hw : Within d f w j) :
    Within d (max e f) (max v w) (max k j) := by
  constructor
  · rcases le_total v w with h | h
    · rw [max_eq_right h]
      exact hw.1.trans (Nat.pow_le_pow_right hd (le_max_right _ _))
    · rw [max_eq_left h]
      exact hv.1.trans (Nat.pow_le_pow_right hd (le_max_left _ _))
  · rcases le_total e f with h | h
    · rw [max_eq_right h]
      exact hw.2.trans (Nat.mul_le_mul (le_max_right _ _) (Nat.pow_le_pow_left (le_max_right _ _) 2))
    · rw [max_eq_left h]
      exact hv.2.trans (Nat.mul_le_mul (le_max_left _ _) (Nat.pow_le_pow_left (le_max_left _ _) 2))

private theorem Within.growth {d e u k v τ : ℕ} (hu : Within d e u k) (hk : k ≤ 8)
    (hb : Band v (τ * u)) : Growth d e v τ := by
  constructor
  · calc
      _ ≤ τ ^ 2 * (8 * u ^ 2) := Nat.mul_le_mul_left _ (hu.2.trans (Nat.mul_le_mul_right _ hk))
      _ = 8 * (τ * u) ^ 2 := by ring
      _ ≤ 8 * (128 * v) ^ 2 := Nat.mul_le_mul_left _ (Nat.pow_le_pow_left hb.1 2)
      _ = _ := by ring
  · apply (Nat.pow_le_pow_left hb.2 2).trans
    rw [mul_pow, mul_pow]
    exact Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ hu.1)

private theorem Within.single {d e u k v : ℕ} (hu : Within d e u k) (hk : k ≤ 8)
    (hb : Band v u) : Growth d e v 1 := by
  apply hu.growth hk
  rwa [one_mul]

/-- The complete §4.4 table for exact ledgers. Chord work is for τ steps. -/
theorem exponent_bounds (hx : Balanced x) (r : Mode) (τ ν ℓ : ℕ) (hτ : 0 < τ)
    (hn : Within x.d ν x.n 2) (hl : Within x.d ℓ x.L 2) :
    Growth x.d (ℓ + max (ν + 4) (2 * ν + 2)) (x.dense r).cost 1 ∧
    Growth x.d (ℓ + max 4 (if r.streamed then ν + 2 else 2 * ν + 2)) (x.dense r).peak 1 ∧
    Growth x.d (ℓ + max (ν + 3) 4) (x.chord.period τ) τ ∧
    Growth x.d (max (ℓ + 3) (ν + 2)) x.chord.peak 1 := by
  have hd : Within x.d 2 x.d 1 := ⟨le_rfl, by rw [one_mul]⟩
  have ha : Within x.d 1 x.a 2 := by
    rw [Within, pow_one, hx.square]
    omega
  have hd₂ : Within x.d 4 (x.d ^ 2) 1 := by rw [sq]; exact hd.mul hd
  have hn₂ : Within x.d (2 * ν) (x.n ^ 2) 4 := by rw [sq, two_mul]; exact hn.mul hn
  have hda := hd.mul ha
  have hnd := hn.mul hd
  have hscore := hn₂.mul hd
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact (hl.mul (Within.sup hx.width (hn.mul hd₂) hscore)).single (by decide)
      (dense_step_bounds hx r)
  · have ht : Within x.d (if r.streamed then ν + 2 else 2 * ν + 2) (tapeScale x r.streamed) 4 := by
      unfold tapeScale
      split
      · exact ⟨hnd.1, hnd.2.trans (Nat.mul_le_mul_right _ (by decide))⟩
      · exact hscore
    exact (hl.mul (Within.sup hx.width hd₂ ht)).single (by decide) (dense_peak_bounds hx r)
  · exact (hl.mul (Within.sup hx.width (hn.mul hda) hd₂)).growth (by decide)
      (chord_step_bounds hx τ hτ)
  · exact (Within.sup hx.width (hl.mul hda) hnd).single (by decide) (chord_peak_bounds hx)

/-- Real exponents in the original, undoubled units. -/
theorem exponent_dichotomy (ν ℓ : ℝ) (hn : 0 < ν) (hl : 0 ≤ ℓ) :
    ℓ + max (ν + 3 / 2) 2 < ℓ + max (ν + 2) (2 * ν + 1) ∧
    max (ℓ + 3 / 2) (ν + 1) < ℓ + max 2 (2 * ν + 1) ∧
    (max (ℓ + 3 / 2) (ν + 1) < ℓ + max 2 (ν + 1) ↔ ν < 1 ∨ 0 < ℓ) := by
  have hd := le_max_left (ν + 2) (2 * ν + 1)
  have hm := le_max_left (2 : ℝ) (2 * ν + 1)
  have hm' := le_max_right (2 : ℝ) (2 * ν + 1)
  have hs := le_max_left (2 : ℝ) (ν + 1)
  have hs' := le_max_right (2 : ℝ) (ν + 1)
  refine ⟨?_, ?_, ?_⟩
  · rw [add_lt_add_iff_left, max_lt_iff]
    constructor <;> linarith
  · rw [max_lt_iff]
    constructor <;> linarith
  · rw [max_lt_iff]
    constructor
    · rintro ⟨_, h⟩
      by_cases hν : ν < 1
      · exact Or.inl hν
      · rw [max_eq_right (by linarith : 2 ≤ ν + 1)] at h
        exact Or.inr (by linarith)
    · intro h
      exact ⟨by linarith, by rcases h with h | h <;> linarith⟩

private theorem gain_of_bands {a b u v s : ℕ} (ha : Band a u) (hb : Band b v)
    (h : s * u ≤ v) : s * a ≤ 384000000 * b := by
  calc
    _ ≤ s * (3000000 * u) := Nat.mul_le_mul_left _ ha.2
    _ = 3000000 * (s * u) := by ring
    _ ≤ 3000000 * (128 * b) := Nat.mul_le_mul_left _ (h.trans hb.1)
    _ = _ := by ring

/-- At N = d, L = a = √(d/2), each gain is at least a / 384000000. -/
theorem diagonal_gains (hx : Balanced x) (hn : x.n = x.d) (hl : x.L = x.a)
    (r : Mode) (τ : ℕ) (hτ : 0 < τ) :
    x.a * x.chord.period τ ≤ 384000000 * (τ * (x.dense r).cost) ∧
    x.a * x.chord.peak ≤ 384000000 * (x.dense r).peak := by
  have ha : x.a ^ 2 ≤ x.d := by rw [hx.square]; omega
  have ha' := (Nat.le_self_pow (by decide : 2 ≠ 0) x.a).trans ha
  have hd := dense_step_bounds hx r
  have hτd : Band (τ * (x.dense r).cost)
      (τ * (x.L * max (x.n * x.d ^ 2) (x.n ^ 2 * x.d))) := by
    rw [Band, mul_left_comm 128, mul_left_comm 3000000]
    exact ⟨Nat.mul_le_mul_left _ hd.1, Nat.mul_le_mul_left _ hd.2⟩
  constructor
  · apply gain_of_bands (chord_step_bounds hx τ hτ) hτd
    rw [hn, mul_left_comm x.a τ, mul_left_comm x.a x.L]
    apply Nat.mul_le_mul_left
    apply Nat.mul_le_mul_left
    rw [mul_max_of_nonneg _ _ (Nat.zero_le x.a), max_le_iff]
    constructor
    · apply le_trans _ (le_max_left _ _)
      linarith only [Nat.mul_le_mul_left (x.d ^ 2) ha]
    · apply le_trans _ (le_max_left _ _)
      exact Nat.mul_le_mul_right _ ha'
  · apply gain_of_bands (chord_peak_bounds hx) (dense_peak_bounds hx r)
    apply le_trans _ (Nat.mul_le_mul_left _ (le_max_left _ _))
    rw [hn, hl, mul_max_of_nonneg _ _ (Nat.zero_le x.a), max_le_iff]
    exact ⟨by linarith only [Nat.mul_le_mul_left (x.a * x.d) ha], by rw [sq]⟩

/-- Diagonal production family with `N = d = 2^(2k+1)` and `L = a = b = 2^k`. -/
def diagonal (k : ℕ) :=
  production (2 * k + 1) (2 ^ (2 * k + 1)) (2 ^ k) (2 ^ k) (2 ^ k)

private theorem diagonal_balanced (k : ℕ) (hk : 3 ≤ k) : Balanced (diagonal k) := by
  have hd : 64 ∣ 2 ^ (2 * k + 1) := Nat.pow_dvd_pow 2 (show 6 ≤ 2 * k + 1 by omega)
  refine ⟨rfl, ?_, ?_, ?_, rfl, ?_, rfl, le_rfl, (by decide : 0 < 128), le_rfl, ?_⟩
  · change 0 < 2 ^ (2 * k + 1)
    positivity
  · change 0 < 2 ^ k
    positivity
  · exact (Nat.mul_div_cancel' hd).symm
  · change 2 ^ (2 * k + 1) = 2 * (2 ^ k) ^ 2
    rw [pow_succ, mul_comm 2 k, pow_mul, mul_comm]
  · exact Nat.sub_le _ _

/-- All sufficiently large admissible points pass every fixed equal-step target,
including for both streamed schedules. -/
theorem every_milestone (z : ℕ) :
    ∃ k₀ : ℕ, ∀ k ≥ k₀, Balanced (diagonal k) ∧
      ∀ r : Mode, clears (diagonal k) r z := by
  refine ⟨max 3 ((384000000 * z).log2 + 1), ?_⟩
  intro k hk
  have hx := diagonal_balanced k (by omega)
  have ha : 384000000 * z ≤ (diagonal k).a := by
    change 384000000 * z ≤ 2 ^ k
    exact Nat.lt_log2_self.le.trans (Nat.pow_le_pow_right (by decide) (by omega))
  refine ⟨hx, ?_⟩
  intro r
  obtain ⟨hc, hm⟩ := diagonal_gains hx rfl rfl r 4 (by decide)
  constructor
  · have ht := (Nat.mul_le_mul_right _ ha).trans hc
    rw [mul_assoc] at ht
    exact Nat.le_of_mul_le_mul_left ht (by decide)
  · have ht := (Nat.mul_le_mul_right _ ha).trans hm
    rw [mul_assoc] at ht
    exact Nat.le_of_mul_le_mul_left ht (by decide)

theorem fixed_depth_ceiling (hx : Balanced x) (hn : x.d ≤ x.n) (r : Mode)
    (hs : r.streamed = true) :
    (x.dense r).peak ≤ 3000000 * x.L * x.chord.peak := by
  have hd := (dense_peak_bounds hx r).2
  have ht : x.d ^ 2 ≤ x.n * x.d := by rw [sq]; exact Nat.mul_le_mul_right _ hn
  have hc := hx.chord_cache.1
  have hp : x.n * x.d ≤ x.chord.peak := hc.trans (Nat.le_add_left _ _)
  simp only [tapeScale, hs, ↓reduceIte, max_eq_right ht] at hd
  rw [← mul_assoc] at hd
  exact hd.trans (Nat.mul_le_mul_left _ hp)

end MLResearch.ATGJointSpacetimeScaling
