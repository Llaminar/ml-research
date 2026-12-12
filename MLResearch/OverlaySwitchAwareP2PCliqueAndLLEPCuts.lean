/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common

/-!
# Switch-local follower exchange, shared payload slots and two-hit residency

Count the directed legs of a leader broadcast and reverse them for the return fold.
The fabric bound separates the two phases. The row model includes synchronization.
Weight transfers use integer slots on a rooted tree with a shared DDR budget.
The residency comparison charges a promotion after its triggering access.
-/

namespace MLResearch.OverlaySwitchAwareP2PCliqueAndLLEPCuts

noncomputable section

open Finset

/-! ## A leader on A, with optional followers below B -/

/-- Copy counts for P0b. P2b reverses each leg with the output payload. -/
structure Plan where
  /-- Host copies into A. -/
  hostA : ℕ
  /-- Host copies into B. -/
  hostB : ℕ
  /-- A-local peer copies. -/
  localA : ℕ
  /-- B-local peer copies. -/
  localB : ℕ
  /-- Peer copies from A to B. -/
  remote : ℕ

/-- One leader among the positive number of A participants. -/
def merged (ka kb : ℕ) : Plan := ⟨1, 0, ka - 1, 0, kb⟩

/-- Two nonempty groups with one leader each. -/
def partitioned (ka kb : ℕ) : Plan := ⟨1, 1, ka - 1, kb - 1, 0⟩

/-- Each participant on A accesses host memory directly. -/
def direct (k : ℕ) : Plan := ⟨k, 0, 0, 0, 0⟩

/-- DDR volume for one phase, or for the sum of the two payloads. -/
def Plan.ddr (p : Plan) (b : ℝ) := (p.hostA + p.hostB : ℝ) * b

/-- Broadcast bytes in the order A inbound, A outbound, B inbound, B outbound. -/
def Plan.links (p : Plan) (b : ℝ) : ℝ × ℝ × ℝ × ℝ :=
  (p.hostA * b, p.remote * b, (p.hostB + p.remote : ℝ) * b, 0)

/-- Crossbar volume at each switch, including one visit per crossing leg at each end. -/
def Plan.crossbars (p : Plan) (b : ℝ) : ℝ × ℝ :=
  ((p.hostA + p.localA + p.remote : ℝ) * b, (p.hostB + p.localB + p.remote : ℝ) * b)

/-- Largest directional uplink load. B inbound covers A outbound for nonnegative bytes. -/
def Plan.peak (p : Plan) (b : ℝ) := max (p.links b).1 (p.links b).2.2.1

/-- Ideal full-duplex uplink and aggregate DDR floor for a single phase. -/
def Plan.phase (p : Plan) (b up mem : ℝ) := max (p.peak b / up) (p.ddr b / mem)

/-- Ordered P0b and P2b service floors with the same rates in both directions. -/
def Plan.time (p : Plan) (x y up mem : ℝ) := p.phase x up mem + p.phase y up mem

/-- A local star pays one copy in each direction and K crossbar visits per phase. -/
theorem single_switch_traffic {k : ℕ} (hk : 1 ≤ k) (x y : ℝ) :
    (merged k 0).links x = (x, 0, 0, 0) ∧ (merged k 0).links y = (y, 0, 0, 0) ∧
    (merged k 0).ddr (x + y) = x + y ∧
    (merged k 0).crossbars (x + y) = (k * (x + y), 0) := by
  simp [Plan.links, Plan.ddr, Plan.crossbars, merged, Nat.cast_sub hk]

/-- Both DDR and peak uplink save exactly (K − 1)/K of direct traffic. -/
theorem single_switch_clique_uplink_savings {k : ℕ} (hk : 0 < k) {b : ℝ} (hb : 0 < b) :
    ((direct k).peak b - (merged k 0).peak b) / (direct k).peak b =
      ((k : ℝ) - 1) / k ∧
    ((direct k).ddr b - (merged k 0).ddr b) / (direct k).ddr b =
      ((k : ℝ) - 1) / k := by
  have h : 0 < (k : ℝ) * b := by positivity
  simp [Plan.peak, Plan.links, Plan.ddr, direct, merged, max_eq_left h.le, max_eq_left hb.le]
  field_simp

/-- A split star consumes both shared uplinks. Local leaders double DDR instead. -/
theorem split_clique_traffic {ka kb : ℕ} (ha : 1 ≤ ka) (hb : 1 ≤ kb) (b : ℝ) :
    (merged ka kb).links b = (b, kb * b, kb * b, 0) ∧
    (partitioned ka kb).links b = (b, 0, b, 0) ∧
    (merged ka kb).ddr b = b ∧ (partitioned ka kb).ddr b = 2 * b ∧
    (merged ka kb).crossbars b = ((ka + kb : ℝ) * b, kb * b) ∧
    (partitioned ka kb).crossbars b = (ka * b, kb * b) := by
  norm_num [Plan.links, Plan.ddr, Plan.crossbars, merged, partitioned, Nat.cast_sub ha,
    Nat.cast_sub hb]

/-- A phase scales linearly with payload even when DDR sets the floor. -/
theorem phase_scales (p : Plan) {b : ℝ} (hb : 0 ≤ b) (u d : ℝ) :
    p.phase b u d = p.phase 1 u d * b := by
  simp only [Plan.phase, Plan.peak, Plan.links, Plan.ddr, mul_one, max_mul_of_nonneg _ _ hb,
    div_mul_eq_mul_div]

private theorem unit_times (ka kb : ℕ) (hk : 1 ≤ kb) (u d : ℝ) :
    (partitioned ka kb).phase 1 u d = max (1 / u) (2 / d) ∧
    (merged ka kb).phase 1 u d = max (kb / u) (1 / d) := by
  have h : (1 : ℝ) ≤ kb := by exact_mod_cast hk
  norm_num [Plan.phase, Plan.peak, Plan.links, Plan.ddr, partitioned, merged, max_eq_right h]

/-- Exact comparison for positive total payload. Only the remote population matters. -/
theorem split_clique_worse_than_two_local_cliques (ka : ℕ) {kb : ℕ} (hk : 1 ≤ kb)
    {x y u d : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) (hxy : 0 < x + y)
    (hu : 0 < u) (hd : 0 < d) :
    (partitioned ka kb).time x y u d < (merged ka kb).time x y u d ↔
      1 < kb ∧ 2 * u < kb * d := by
  obtain ⟨hl, hm⟩ := unit_times ka kb hk u d
  have h : 1 / d ≤ max (1 / u) (2 / d) :=
    le_max_of_le_right (div_le_div_of_nonneg_right (by norm_num) hd.le)
  simp only [Plan.time, phase_scales _ hx, phase_scales _ hy, hl, hm, ← mul_add,
    mul_lt_mul_iff_left₀ hxy, lt_max_iff, not_lt.mpr h, or_false, max_lt_iff,
    div_lt_div_iff_of_pos_right hu, div_lt_div_iff₀ hd hu, Nat.one_lt_cast]

/-- With two remote peers, the exact boundary is equality of DDR and uplink rates. -/
theorem dual_switch_four_gpu {x y u d : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y)
    (hxy : 0 < x + y) (hu : 0 < u) (hd : 0 < d) :
    (partitioned 2 2).time x y u d < (merged 2 2).time x y u d ↔ u < d := by
  rw [split_clique_worse_than_two_local_cliques 2 (by decide : 1 ≤ 2) hx hy hxy hu hd]
  norm_num

/-! ## Row threshold -/

/-- Direct host-mapped time with shared host bandwidth. -/
def directTime (k : ℕ) (m b host compute : ℝ) := compute + k * m * b / host

/-- One host copy, effective peer service, two barriers and a skew penalty. -/
def peerTime (m b host sw compute bar skew : ℝ) :=
  compute + m * b * (1 / host + 1 / sw) + 2 * bar + skew

/-- Time saved per row before the fixed synchronization charge. -/
def delta (k : ℕ) (b host sw : ℝ) := b * (((k : ℝ) - 1) / host - 1 / sw)

/-- Indifference point when per-row savings are positive. -/
def threshold (k : ℕ) (b host sw overhead : ℝ) := overhead / delta k b host sw

/-- The shared compute term cancels exactly. -/
theorem row_time_gap (k : ℕ) (m b h s c t z : ℝ) :
    directTime k m b h c - peerTime m b h s c t z = m * delta k b h s - (2 * t + z) := by
  unfold directTime peerTime delta
  ring

/-- P2P wins above the threshold, loses below it and ties exactly on it. -/
theorem p2p_row_crossover_exact {k : ℕ} {b h s : ℝ} (hd : 0 < delta k b h s)
    (m c t z : ℝ) :
    (peerTime m b h s c t z < directTime k m b h c ↔ threshold k b h s (2 * t + z) < m) ∧
    (directTime k m b h c < peerTime m b h s c t z ↔ m < threshold k b h s (2 * t + z)) ∧
    (directTime k m b h c = peerTime m b h s c t z ↔ m = threshold k b h s (2 * t + z)) := by
  have hg := row_time_gap k m b h s c t z
  rw [threshold, div_lt_iff₀ hd, lt_div_iff₀ hd, eq_div_iff hd.ne']
  refine ⟨?_, ?_, ?_⟩ <;> constructor <;> intro <;> linarith

/-- The first winning integer is floor plus one, including at an integral tie. -/
theorem first_winning_row {k : ℕ} {b h s t z : ℝ} (hd : 0 < delta k b h s)
    (ho : 0 ≤ 2 * t + z) (m : ℕ) (c : ℝ) :
    peerTime m b h s c t z < directTime k m b h c ↔
      ⌊threshold k b h s (2 * t + z)⌋₊ + 1 ≤ m := by
  rw [(p2p_row_crossover_exact hd m c t z).1, Nat.succ_le_iff,
    Nat.floor_lt (show 0 ≤ threshold k b h s (2 * t + z) from div_nonneg ho hd.le)]

/-- A nonpositive slope cannot pay back nonnegative synchronization costs. -/
theorem no_crossover {k : ℕ} {m b h s t z : ℝ} (hd : delta k b h s ≤ 0)
    (hm : 0 ≤ m) (ho : 0 ≤ 2 * t + z) (c : ℝ) :
    directTime k m b h c ≤ peerTime m b h s c t z := by
  linarith [row_time_gap k m b h s c t z, mul_nonpos_of_nonneg_of_nonpos hm hd]

/-- Vary one input at a time, holding effective peer service fixed. -/
theorem p2p_monotone_in_clique_and_width {k k' : ℕ} {b b' h h' s o o' : ℝ}
    (hk : 1 < k) (hkk : k < k') (hb : 0 < b) (hbb : b < b')
    (hh : 0 < h') (hhh : h' < h) (ho : 0 < o) (hoo : o < o') (hd : 0 < delta k b h s) :
    threshold k' b h s o < threshold k b h s o ∧
    threshold k b' h s o < threshold k b h s o ∧
    threshold k b h' s o < threshold k b h s o ∧
    threshold k b h s o < threshold k b h s o' := by
  have hk₁ : 0 < (k : ℝ) - 1 := sub_pos.mpr (by exact_mod_cast hk)
  have hr : 0 < ((k : ℝ) - 1) / h - 1 / s := pos_of_mul_pos_right hd hb.le
  refine ⟨div_lt_div_of_pos_left ho hd ?_, div_lt_div_of_pos_left ho hd ?_,
    div_lt_div_of_pos_left ho hd ?_, (div_lt_div_iff_of_pos_right hd).mpr hoo⟩
  · exact mul_lt_mul_of_pos_left (sub_lt_sub_right
      ((div_lt_div_iff_of_pos_right (hh.trans hhh)).mpr
        (sub_lt_sub_right (by exact_mod_cast hkk) _)) _) hb
  · exact mul_lt_mul_of_pos_right hbb hr
  · exact mul_lt_mul_of_pos_left (sub_lt_sub_right (div_lt_div_of_pos_left hk₁ hh hhh) _) hb

/-! ## Valid unit-payload manifests and rated cuts -/

/-- A logical copy. Staging expands it into two legs through host memory. -/
structure Transfer (E : Type) where
  /-- Source participant. -/
  src : E
  /-- Destination participant. -/
  dst : E
  /-- Whether the transfer writes and then reads a host buffer. -/
  staged : Bool

/-- The empty path is the root. Each nonempty prefix identifies a bridge. -/
structure Fabric (E : Type) where
  /-- Root-first attachment paths. -/
  path : E → List ℕ
  /-- Retained shared uplinks. -/
  links : Finset (List ℕ)
  /-- Directional capacity in endpoint payloads per slot. -/
  rate : List ℕ → ℚ
  /-- Aggregate DDR capacity in the same units. -/
  memory : ℚ
  /-- Each retained rate is positive. -/
  rated : ∀ b ∈ links, 0 < rate b
  /-- The memory service is live. -/
  live : 0 < memory

section Waves

variable {I E : Type} [Fintype I]

/-- Number of logical copies on the busiest send or receive lane. -/
def endpointSlots [Fintype E] [DecidableEq E] (w : I → Transfer E) : ℕ :=
  univ.sup fun p => max (∑ i, if (w i).src = p then 1 else 0)
    (∑ i, if (w i).dst = p then 1 else 0)

/-- Outbound (true) or inbound (false) count. A staged leg crosses even a common ancestor. -/
def load (f : Fabric E) (w : I → Transfer E) (b : List ℕ) (out : Bool) : ℕ :=
  ∑ i, let t := w i
       let u := if out then t.src else t.dst
       let v := if out then t.dst else t.src
       if b <+: f.path u ∧ (t.staged = true ∨ ¬ b <+: f.path v) then 1 else 0

/-- Peak full-duplex demand on one uplink. -/
def peakLoad (f : Fabric E) (w : I → Transfer E) (b : List ℕ) : ℕ :=
  max (load f w b true) (load f w b false)

/-- Serialized DDR work, charging both operations on the shared channel. -/
def memoryLoad (w : I → Transfer E) : ℕ := ∑ i, if (w i).staged then 2 else 0

variable [Fintype E] [DecidableEq E]

/-- Minimum whole slots satisfying the endpoint, uplink and memory capacity constraints. -/
def cutSlots (f : Fabric E) (w : I → Transfer E) : ℕ :=
  max (endpointSlots w) (max (f.links.sup fun b => ⌈(peakLoad f w b : ℚ) / f.rate b⌉₊)
    ⌈(memoryLoad w : ℚ) / f.memory⌉₊)

/-- Adding shared cuts can only raise the lane bound. -/
theorem endpoint_slots_undercount_fabric (f : Fabric E) (w : I → Transfer E) :
    endpointSlots w ≤ cutSlots f w :=
  le_max_left _ _

/-- Exact capacity test, including fractional relative link rates. -/
theorem cut_slots_le_iff (f : Fabric E) (w : I → Transfer E) (n : ℕ) :
    cutSlots f w ≤ n ↔ endpointSlots w ≤ n ∧
      (∀ b ∈ f.links, (peakLoad f w b : ℚ) ≤ n * f.rate b) ∧
      (memoryLoad w : ℚ) ≤ n * f.memory := by
  simp only [cutSlots, max_le_iff, Finset.sup_le_iff, Nat.ceil_le, div_le_iff₀ f.live]
  exact and_congr_right' (and_congr_left' (forall_congr' fun b =>
    forall_congr' fun hb => div_le_iff₀ (f.rated b hb)))

/-- Nonempty manifests necessarily request positive endpoint slots. -/
theorem endpoint_slots_positive [Nonempty I] (w : I → Transfer E) : 0 < endpointSlots w := by
  obtain ⟨j⟩ := ‹Nonempty I›
  unfold endpointSlots
  apply lt_of_lt_of_le _ (le_sup (mem_univ (w j).src))
  apply lt_of_lt_of_le _ (le_max_left _ _)
  rw [sum_boole, Nat.cast_id]
  exact card_pos.mpr ⟨j, by simp⟩

/-- Two switches with k endpoints each and one slot per direction per bridge. -/
def dualFabric (k : ℕ) : Fabric (Fin k × Bool) where
  path p := if p.2 then [0] else [1]
  links := {[0], [1]}
  rate _ := 1
  memory := 1
  rated _ _ := by norm_num
  live := by norm_num

/-- Each A endpoint sends once to its corresponding B endpoint. -/
def matching (k : ℕ) (stage : Bool) (i : Fin k) : Transfer (Fin k × Bool) :=
  ⟨(i, true), (i, false), stage⟩

/-- Independent pairs occupy exactly one endpoint slot for every nonempty matching. -/
theorem matching_endpoint_slots {k : ℕ} (hk : 0 < k) (stage : Bool) :
    endpointSlots (matching k stage) = 1 := by
  have each (p : Fin k × Bool) :
      max (∑ i, if (matching k stage i).src = p then 1 else 0)
        (∑ i, if (matching k stage i).dst = p then 1 else 0) = (1 : ℕ) := by
    obtain ⟨j, a⟩ := p
    cases a <;> simp [matching]
  unfold endpointSlots
  rw [funext each, sup_const ⟨(⟨0, hk⟩, true), mem_univ _⟩]

private theorem matching_cut_slots {k : ℕ} (hk : 0 < k) (stage : Bool) :
    cutSlots (dualFabric k) (matching k stage) = max k (if stage then k * 2 else 0) := by
  rw [cutSlots, matching_endpoint_slots hk]
  cases stage <;> simp [dualFabric, peakLoad, load, matching, memoryLoad, List.prefix_iff_eq_take,
    Finset.sup_insert] <;> norm_cast
  rw [Nat.ceil_natCast]
  omega

/-- Exact k-fold gap. For k = 2 the two edges are 0 → 2 and 1 → 3. -/
theorem cross_switch_undercount {k : ℕ} (hk : 0 < k) :
    endpointSlots (matching k false) = 1 ∧ cutSlots (dualFabric k) (matching k false) = k := by
  exact ⟨matching_endpoint_slots hk _, by simp [matching_cut_slots hk]⟩

/-- A unit-rate aggregate DDR channel raises the gap to exactly 2k. -/
theorem staged_ddr_undercount {k : ℕ} (hk : 0 < k) :
    endpointSlots (matching k true) = 1 ∧ cutSlots (dualFabric k) (matching k true) = 2 * k := by
  refine ⟨matching_endpoint_slots hk _, ?_⟩
  rw [matching_cut_slots hk]
  simp only [ite_true]
  omega

/-- For positive slots, all other receipt checks are fixed by the original wave. -/
def valid (other : Prop) (gain floor slots : ℕ) : Prop :=
  other ∧ 0 < slots ∧ 0 < gain ∧ slots * floor ≤ gain

/-- A tightened receipt passes every original check on the same nonempty wave. -/
theorem tightened_slots_preserves_load_spread_proof [Nonempty I] (f : Fabric E)
    (w : I → Transfer E) {other : Prop} {gain floor : ℕ}
    (h : valid other gain floor (cutSlots f w)) : valid other gain floor (endpointSlots w) :=
  ⟨h.1, endpoint_slots_positive w, h.2.2.1,
    (Nat.mul_le_mul_right floor (endpoint_slots_undercount_fabric f w)).trans h.2.2.2⟩

/-- The exact set of newly rejected gains is a half-open integer interval. -/
theorem false_positive_interval [Nonempty I] (f : Fabric E) (w : I → Transfer E)
    {other : Prop} (ok : other) {gain : ℕ} (hg : 0 < gain) (floor : ℕ) :
    valid other gain floor (endpointSlots w) ∧ ¬ valid other gain floor (cutSlots f w) ↔
      endpointSlots w * floor ≤ gain ∧ gain < cutSlots f w * floor := by
  have he := endpoint_slots_positive w
  have hc := he.trans_le (endpoint_slots_undercount_fabric f w)
  simp [valid, ok, he, hc, hg]

/-- At one floor's worth of gain the dual-switch pair passes only the old test. -/
theorem dual_switch_false_positive {floor : ℕ} (hf : 0 < floor) :
    valid True floor floor (endpointSlots (matching 2 false)) ∧
    ¬ valid True floor floor (cutSlots (dualFabric 2) (matching 2 false)) := by
  obtain ⟨he, hc⟩ := cross_switch_undercount (by decide : 0 < 2)
  rw [false_positive_interval _ _ trivial hf, he, hc]
  omega

end Waves

variable {E : Type}

/-! ## Cold experts within one reuse horizon -/

/-- At an access, w is the current window and past lists earlier window IDs.
The two counters together distinguish the second touch even across a boundary. -/
theorem two_hit_trigger (w : ℕ) (past : List ℕ) :
    (2 ≤ (w :: past).count w ∨ 2 ≤ (w :: past).toFinset.card) ↔ 0 < past.length := by
  cases past with
  | nil => simp
  | cons v vs =>
    refine iff_of_true ?_ (by simp)
    by_cases h : w = v
    · left
      subst v
      simp only [List.count_cons_self]
      omega
    · right
      exact one_lt_card.mpr ⟨w, by simp, v, by simp, h⟩

/-- Each member of s has one initial miss. The list records every subsequent touch. -/
def recurring (s : Finset E) (later : E → List ℕ) :=
  s.filter fun e => 0 < (later e).length

/-- Fraction of the cold cohort with no later touch. Empty cohorts have fraction zero. -/
def oneShot [DecidableEq E] (s : Finset E) (later : E → List ℕ) : ℝ :=
  ((s \ recurring s later).card : ℝ) / s.card

/-- Total bytes for one upload per selected expert. -/
def migration (s : Finset E) (b : ℝ) := ∑ _ ∈ s, b

/-- Hits after promotion on the first touch, with no eviction in the horizon. -/
def earlyHits (s : Finset E) (later : E → List ℕ) := ∑ e ∈ s, (later e).length

/-- Hits after promotion on the second touch, with no cap or eviction. -/
def lateHits (s : Finset E) (later : E → List ℕ) := ∑ e ∈ s, ((later e).length - 1)

variable (s : Finset E) (later : E → List ℕ)

/-- The one-shot share is a probability and its complement counts recurring experts. -/
theorem one_shot_fraction [DecidableEq E] (hs : s.Nonempty) :
    0 ≤ oneShot s later ∧ oneShot s later ≤ 1 ∧
    (1 - oneShot s later) * s.card = (recurring s later).card := by
  have hn : (0 : ℝ) < s.card := by exact_mod_cast card_pos.mpr hs
  have hsub : recurring s later ⊆ s := filter_subset _ _
  unfold oneShot
  refine ⟨by positivity, (div_le_one hn).mpr ?_, ?_⟩
  · exact_mod_cast card_le_card (sdiff_subset (t := recurring s later) (s := s))
  · rw [sub_mul, one_mul, div_mul_cancel₀ _ hn.ne', card_sdiff_of_subset hsub,
      Nat.cast_sub (card_le_card hsub)]
    ring

/-- One-hit LRU pays N uploads, with exactly φ₁ N uploads yielding zero hits. -/
theorem naive_lru_thrash_cost [DecidableEq E] (hs : s.Nonempty) (b : ℝ) :
    migration s b = s.card * b ∧
    migration (s \ recurring s later) b = oneShot s later * s.card * b := by
  have hn : (0 : ℝ) < s.card := by exact_mod_cast card_pos.mpr hs
  simp [migration, oneShot, div_mul_cancel₀ _ hn.ne']

/-- Exact surviving volume, including zero bytes when the entire cohort is one-shot. -/
theorem two_hit_volume [DecidableEq E] (hs : s.Nonempty) (b : ℝ) :
    migration (recurring s later) b = (1 - oneShot s later) * migration s b := by
  rw [(naive_lru_thrash_cost s later hs b).1, ← mul_assoc, (one_shot_fraction s later hs).2.2]
  simp [migration]

/-- The ratio is finite only with positive bytes and at least one recurring expert. -/
theorem two_hit_filter_exact_migration_reduction [DecidableEq E] (hr : (recurring s later).Nonempty)
    {b : ℝ} (hb : 0 < b) :
    migration s b / migration (recurring s later) b = 1 / (1 - oneShot s later) := by
  have hs : s.Nonempty := hr.mono (filter_subset _ _)
  have hn : 0 < migration s b := by
    rw [(naive_lru_thrash_cost s later hs b).1]
    exact mul_pos (by exact_mod_cast card_pos.mpr hs) hb
  rw [two_hit_volume s later hs, div_mul_eq_div_div_swap, div_self hn.ne']

/-- A budgeted subset cannot upload more than either the cap or the uncapped filter. -/
theorem capped_migration {selected : Finset E} {cap : ℕ} {b : ℝ} (hb : 0 ≤ b)
    (h : selected ⊆ recurring s later) (hc : selected.card ≤ cap) :
    migration selected b ≤ min (cap * b) (migration (recurring s later) b) := by
  simp only [migration, sum_const, nsmul_eq_mul, le_min_iff]
  exact ⟨mul_le_mul_of_nonneg_right (by exact_mod_cast hc) hb,
    mul_le_mul_of_nonneg_right (by exact_mod_cast card_le_card h) hb⟩

/-- Exactly one potential hit per recurring expert pays for the second observation. -/
theorem two_hit_lost_hits :
    earlyHits s later = lateHits s later + (recurring s later).card := by
  unfold earlyHits lateHits recurring
  rw [← Nat.cast_id (s.filter _).card, ← sum_boole, ← sum_add_distrib]
  apply sum_congr rfl
  intro e _
  split <;> omega

/-- Increment over static residency in common cost units, net of exposed migration. -/
def benefit (hits uploads : ℕ) (value cost : ℝ) := hits * value - uploads * cost

/-- With arbitrary reuse counts, extra hits must pay for promotions and the
avoided one-shot uploads must pay for the lost hits. -/
theorem two_hit_dominates_iff [DecidableEq E] (hs : s.Nonempty) (value cost : ℝ) :
    let r := (recurring s later).card
    let paid := benefit (lateHits s later) r value cost
    (0 < paid ∧ benefit (earlyHits s later) s.card value cost < paid) ↔
      r * cost < lateHits s later * value ∧
      r * value < oneShot s later * s.card * cost := by
  have h := (one_shot_fraction s later hs).2.2
  dsimp only [benefit]
  rw [two_hit_lost_hits, Nat.cast_add, sub_pos]
  apply and_congr_right'
  have he : oneShot s later * s.card = s.card - (recurring s later).card := by linarith
  rw [he]
  constructor <;> intro <;> linarith

/-- With r total touches per recurring expert the remaining paid hits are R(r − 2). -/
theorem uniform_reuse_hits {r : ℕ} (hr : 2 ≤ r)
    (h : ∀ e ∈ recurring s later, (later e).length + 1 = r) :
    lateHits s later = (recurring s later).card * (r - 2) := by
  rw [← Nat.nsmul_eq_mul, ← sum_const]
  unfold lateHits
  rw [recurring, sum_filter]
  apply sum_congr rfl
  intro e he
  split
  · rename_i hp
    have := h e (mem_filter.mpr ⟨he, hp⟩)
    omega
  · omega

/-- Exact joint break-even test for a common reuse count and at least one recurrence. -/
theorem uniform_two_hit_dominates_iff [DecidableEq E] {r : ℕ} (hr : 2 ≤ r)
    (h : ∀ e ∈ recurring s later, (later e).length + 1 = r)
    (hrec : (recurring s later).Nonempty) (value cost : ℝ) :
    let paid := benefit (lateHits s later) (recurring s later).card value cost
    (0 < paid ∧ benefit (earlyHits s later) s.card value cost < paid) ↔
      cost < ((r : ℝ) - 2) * value ∧ (1 - oneShot s later) * value < oneShot s later * cost := by
  have hs : s.Nonempty := hrec.mono (filter_subset _ _)
  have hn : (0 : ℝ) < s.card := by exact_mod_cast card_pos.mpr hs
  have hp : (0 : ℝ) < (recurring s later).card := by exact_mod_cast card_pos.mpr hrec
  refine (two_hit_dominates_iff s later hs value cost).trans ?_
  rw [uniform_reuse_hits s later hr h, Nat.cast_mul,
    Nat.cast_sub hr, Nat.cast_ofNat, mul_assoc, mul_lt_mul_iff_right₀ hp,
    ← (one_shot_fraction s later hs).2.2, mul_right_comm _ (s.card : ℝ) value,
    mul_right_comm _ (s.card : ℝ) cost, mul_lt_mul_iff_left₀ hn]

end

end MLResearch.OverlaySwitchAwareP2PCliqueAndLLEPCuts
