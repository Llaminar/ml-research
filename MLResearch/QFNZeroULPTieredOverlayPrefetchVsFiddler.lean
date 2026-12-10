/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic
import MLResearch.QFNOnlineExpertOverlayCachingAndShift

/-! # Batch 25, Track 82 — cross-layer staging at the TieredOverlay return gate -/

namespace MLResearch.QFNZeroULPTieredOverlayPrefetchVsFiddler

section Overlay

/-- Layer and expert within one immutable model, quant and TP shard. -/
abbrev Key := ℕ × ℕ

/-- Authoritative blocks and disjoint scratch slots. Only completed copies are published. -/
abbrev Banks (α : Type*) := (Key → α) × (ℕ → Option (Key × α))

/-- Publish a completed copy of authoritative block `k` into staging `slot`. -/ def publish {α : Type*} (b : Banks α) (slot : ℕ) (k : Key) : Banks α :=
  (b.1, Function.update b.2 slot (some (k, b.1 k)))

/-- Invariant asserting every tagged staging slot matches the authoritative block image. -/ def Sound {α : Type*} (b : Banks α) : Prop :=
  ∀ i k v, b.2 i = some (k, v) → v = b.1 k

/-- Return the staged payload for `k` iff its assigned slot carries a matching tag. -/ def ready {α : Type*} (b : Banks α) (addr : Key → ℕ) (k : Key) : Option α :=
  (b.2 (addr k)).bind fun (tag, v) => if tag = k then some v else none

/-- A scratch write preserves the entire active image and every other scratch slot. -/
theorem disjoint_publish {α : Type*} (b : Banks α) (i : ℕ) (k : Key) :
    (publish b i k).1 = b.1 ∧ ∀ j ≠ i, (publish b i k).2 j = b.2 j := by
  exact ⟨rfl, fun _ h => Function.update_of_ne h ..⟩

theorem publish_preserves_sound {α : Type*} (b : Banks α) (hb : Sound b) (i : ℕ) (k : Key) :
    Sound (publish b i k) := by
  intro j tag v h
  by_cases hij : j = i
  · subst j
    simp [publish] at h
    obtain ⟨rfl, rfl⟩ := h
    rfl
  · exact hb j tag v (by simpa [publish, hij] using h)

/-- Filter the exact next-layer router's slots. An unselected prediction cannot enter the fold. -/
theorem staged_consumption_iff {α : Type*} (b : Banks α) (addr : Key → ℕ)
    (route : List Key) (k : Key) :
    k ∈ route.filter (fun e => (ready b addr e).isSome) ↔
      k ∈ route ∧ (ready b addr k).isSome := List.mem_filter

theorem resolve_exact {α : Type*} (b : Banks α) (hb : Sound b) (addr : Key → ℕ) (k : Key) :
    (ready b addr k).getD (b.1 k) = b.1 k := by
  unfold ready
  cases h : b.2 (addr k) with
  | none => rfl
  | some p =>
    obtain ⟨tag, v⟩ := p
    by_cases ht : tag = k
    · subst tag
      simpa using hb (addr k) k v h
    · simp [ht]

/-- The slot carries its original gate and token metadata. The step may round at every operation. -/
theorem canonical_fold_exact {α σ Slot : Type*} (b : Banks α) (hb : Sound b)
    (addr : Key → ℕ) (key : Slot → Key) (slots : List Slot) (init : σ)
    (step : σ → Slot → α → σ) :
    slots.foldl (fun s i => step s i ((ready b addr (key i)).getD (b.1 (key i)))) init =
      slots.foldl (fun s i => step s i (b.1 (key i))) init := by
  simp only [resolve_exact b hb]

/-- The join waits for both branches launched after the common attention prefix. -/
theorem tiered_critical_path (attn resident remote : ℕ) :
    max (attn + resident) (attn + remote) = attn + max resident remote := by omega

theorem exposed_return_stall (attn resident remote : ℕ) :
    max (attn + resident) (attn + remote) - (attn + resident) = remote - resident := by omega

end Overlay

section Crossover

/-- Supported QFN expert quantization formats in the Fiddler vs ProMoE crossover matrix. -/ inductive Quant | q2 | q4 | q6 | q8 deriving DecidableEq
/-- Tensor-parallel sharding degree for QFN expert shards. -/ inductive TP | one | two | four deriving DecidableEq

/-- Number of tensor-parallel ranks corresponding to a `TP` degree. -/ def ranks : TP → ℕ | .one => 1 | .two => 2 | .four => 4

/-- Total scalar weights per QFN routed expert (`3 * 2560 * 640`). -/ def weights : ℕ := 3 * 2560 * 640

/-- Decimal payload bytes per rank, excluding padding, pointer tables and transport headers. -/
def expertBytes (q : Quant) (tp : TP) : ℕ :=
  (match q with
    | .q2 => weights / 32 * 10
    | .q4 => weights / 256 * 144
    | .q6 => weights / 256 * 210
    | .q8 => weights / 32 * 34) / ranks tp

theorem exact_geometry :
    weights = 4915200 ∧ [Quant.q2, .q4, .q6, .q8].map (expertBytes · .one) =
      [1536000, 2764800, 4032000, 5222400] := by decide

/-- Multiply elapsed time by link rate to express CPU service and the round trip in bytes. -/
def ship (m activation rate cpu : ℕ) := m * (activation + rate * cpu)

/-- 'fixed' is the exposed expert image after subtracting bytes transferred in slack. -/
def fetch (m rate gpu fixed : ℕ) := fixed + m * (rate * gpu)
/-- Minimum per-expert row occupancy at which weight fetching strictly beats activation shipping. -/ def firstWin (fixed gain : ℕ) := fixed / gain + 1

theorem strict_crossover (m activation rate cpu gpu fixed : ℕ)
    (hg : rate * gpu < activation + rate * cpu) :
    fetch m rate gpu fixed < ship m activation rate cpu ↔
      firstWin fixed (activation + rate * cpu - rate * gpu) ≤ m := by
  have split : activation + rate * cpu =
      rate * gpu + (activation + rate * cpu - rate * gpu) := by omega
  unfold fetch ship firstWin
  conv_lhs => rhs; rw [split, Nat.mul_add]
  have pos : 0 < activation + rate * cpu - rate * gpu := by omega
  rw [Nat.add_comm fixed, Nat.add_lt_add_iff_left, Nat.succ_le_iff, Nat.div_lt_iff_lt_mul pos]

/-- FP32 send + return, 13,200 B/µs, assumed 55 vs 5 µs per participating row. -/
def activationBytes := 2 * 2560 * 4
/-- Per-row byte-equivalent savings of GPU weight execution over CPU activation shipping. -/ def rowGain := activationBytes + 13200 * 55 - 13200 * 5

theorem qfn_crossover_matrix :
    [Quant.q2, .q4, .q6, .q8].map (fun q =>
      [TP.one, .two, .four].map (fun p => firstWin (expertBytes q p) rowGain)) =
      [[3, 2, 1], [5, 3, 2], [6, 3, 2], [8, 4, 2]] := by decide

theorem singleton_large_favors_shipping (q : Quant) (p : TP) (hq : q ≠ .q2) :
    ship 1 activationBytes 13200 55 < fetch 1 13200 5 (expertBytes q p) := by
  cases q <;> cases p <;> first | contradiction | decide

theorem grouped_eight_through_sixteen (q : Quant) (p : TP) (m : ℕ) (hm : 8 ≤ m) :
    fetch m 13200 5 (expertBytes q p) < ship m activationBytes 13200 55 := by
  apply (strict_crossover _ _ _ _ _ _ (by decide)).2
  apply Nat.le_trans _ hm
  cases q <;> cases p <;> decide

/-- At one row, Q2_0 TP4 and IQ2_XXS TP2 (66 B/256 weights) both meet the strict byte bound. -/
theorem small_shard_singleton (b : ℕ) (hb : b < rowGain) :
    fetch 1 13200 5 b < ship 1 activationBytes 13200 55 ∧
    expertBytes .q2 .four < rowGain ∧ weights / 256 * 66 / 2 < rowGain := by
  refine ⟨(strict_crossover _ _ _ _ _ _ (by decide)).2 ?_, by decide⟩
  change b / rowGain + 1 ≤ 1
  simp [Nat.div_eq_of_lt hb]

theorem slack_lowers_crossover (b hidden gain : ℕ) :
    firstWin (b - hidden) gain ≤ firstWin b gain := by
  exact Nat.add_le_add_right (Nat.div_le_div_right (Nat.sub_le ..)) 1

end Crossover

section Lookahead

theorem hidden_prefetch_budget (slack rate b k : ℕ) (hb : 0 < b) :
    k * b ≤ slack * rate ↔ k ≤ slack * rate / b := (Nat.le_div_iff_mul_le hb).symm

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- For a common router input space with identity trunk, 'δ' is the additive update. -/
theorem identity_trunk_logit_drift (w h next δ : V) (hid : next = h + δ) :
    |inner ℝ w (h - next)| ≤ ‖w‖ * ‖δ‖ := by
  simpa [hid] using abs_real_inner_le_norm w (-δ)

theorem router_margin_preserved (w h δ : V) (gap : ‖w‖ * ‖δ‖ < inner ℝ w h) :
    0 < inner ℝ w (h + δ) := by
  have hb := abs_real_inner_le_norm w δ
  rw [abs_le] at hb
  rw [inner_add_right]
  linarith [hb.1]

/-- Mix conditional cold-hit rates under the observed lag-one predecessor distribution. -/
theorem coactivation_precision {n : ℕ} (seen hits : Fin n → ℚ) (total : ℚ)
    (hs : ∀ i, 0 < seen i) :
    (∑ i, seen i / total * (hits i / seen i)) = (∑ i, hits i) / total := by
  rw [Finset.sum_div]
  apply Finset.sum_congr rfl
  intro i _
  field_simp [(hs i).ne']

/-- Split into resident hits and rescued cold slots. Both predictors use the same residency. -/
theorem lag_one_hit_gain (resident carry static : ℚ) :
    (resident + (1 - resident) * carry) - (resident + (1 - resident) * static) =
      (1 - resident) * (carry - static) := by ring

/-- A timely cold hit saves 'saved', a failed speculation adds 'extra', every launch costs 'fee'. -/
def net (π saved extra fee : ℚ) := π * saved - (1 - π) * extra - fee
/-- Critical timely prefetch precision where expected savings per launch break even. -/ def piCrit (saved extra fee : ℚ) := (extra + fee) / (saved + extra)

theorem positive_iff_precision (π saved extra fee : ℚ) (h : 0 < saved + extra) :
    0 < net π saved extra fee ↔ piCrit saved extra fee < π := by
  rw [piCrit, div_lt_iff₀ h]
  unfold net
  constructor <;> intro hp <;> linarith

/-- With n issued copies, the first profitable integer hit count is floor(n πcrit) + 1. -/
theorem minimum_useful_copies (hits n saved extra fee : ℕ) (h : 0 < saved + extra) :
    n * (extra + fee) < hits * (saved + extra) ↔
      n * (extra + fee) / (saved + extra) + 1 ≤ hits := by
  rw [Nat.succ_le_iff, Nat.div_lt_iff_lt_mul h]

end Lookahead

section Obstructions

theorem contention_trap (π saved extra fee : ℚ) (h : 0 < saved + extra)
    (hπ : π < piCrit saved extra fee) : net π saved extra fee < 0 := by
  rw [piCrit, lt_div_iff₀ h] at hπ
  unfold net
  linarith

/-- Stealing a positive fraction of a saturated demand link strictly increases miss time. -/
theorem demand_miss_inflation (time share : ℚ) (ht : 0 < time) (hs : 0 < share)
    (h1 : share < 1) : time < time / (1 - share) := by
  rw [lt_div_iff₀ (by linarith : 0 < 1 - share)]
  nlinarith [mul_pos ht hs]

/-- If DMA aliases an active address, even a single FP32 payload word can change (+0 vs 1). -/
theorem alias_changes_word :
    let live : ℕ → BitVec 32 := fun _ => 0
    let clobbered := Function.update live 0 (0x3f800000 : BitVec 32)
    clobbered 0 ≠ live 0 := by decide

/-- Two distinct tags mapping to one slot: the second publication evicts the first immediately. -/
theorem premature_eviction {α : Type*} (b : Banks α) (k j : Key) (hne : j ≠ k) :
    ready (publish b 0 k) (fun _ => 0) k = some (b.1 k) ∧
    ready (publish (publish b 0 k) 0 j) (fun _ => 0) k = none := by
  simp [ready, publish, hne]

/-- Identity and swapped transitions have identical next-ID frequencies for a fair Boolean
predecessor, yet a carry predictor trained on the first domain misses every second-domain ID. -/
theorem coactivation_shift_witness :
    List.Perm ([true, false].map (! ·)) [true, false] ∧
      ([true, false].filter (fun e => e == !e)).length = 0 := by
  exact ⟨List.Perm.swap .., rfl⟩

open QFNMoEHotSetCachingAndBookendSchedule (jaccard)

/-- For equal-size sets the shared fraction is 2J/(1+J). Average the pointwise bound,
so the archived mean J = 0.059 bounds uniform-in-source shared rank mass by 0.118. -/
theorem oos_uniform_overlap_bound {n : ℕ} (s t : Fin n → Finset ℕ)
    (hs : ∀ i, (s i).card = 50) (ht : ∀ i, (t i).card = 50)
    (mean : (∑ i, jaccard (s i) (t i)) = n * (59 / 1000)) :
    (∑ i, (((s i ∩ t i).card : ℚ) / 50)) ≤ n * (118 / 1000) := by
  calc
    _ ≤ ∑ i, 2 * jaccard (s i) (t i) := by
      apply Finset.sum_le_sum
      intro i _
      rw [QFNOnlineExpertOverlayCachingAndShift.intersection_from_jaccard
        _ _ 50 (by decide) (hs i) (ht i)]
      have hj : 0 ≤ jaccard (s i) (t i) := by unfold jaccard; positivity
      calc
        _ = 2 * jaccard (s i) (t i) / (1 + jaccard (s i) (t i)) := by push_cast; ring
        _ ≤ _ := div_le_self (by linarith) (by linarith)
    _ = _ := by rw [← Finset.mul_sum, mean]; ring

theorem synchronous_q8_loss :
    (395 : ℚ) < expertBytes .q8 .one / (13200 : ℚ) ∧
    (expertBytes .q8 .one : ℚ) / 13200 < 396 ∧
    ship 1 activationBytes 13200 55 < fetch 1 13200 5 (expertBytes .q8 .one) := by
  exact ⟨by norm_num [expertBytes, weights, ranks], by norm_num [expertBytes, weights, ranks],
    singleton_large_favors_shipping _ _ (by decide)⟩

end Obstructions

end MLResearch.QFNZeroULPTieredOverlayPrefetchVsFiddler
