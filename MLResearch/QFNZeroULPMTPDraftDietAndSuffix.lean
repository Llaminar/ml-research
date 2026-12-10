/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common

/-! # Track 77. Exact target observations with inexpensive speculative proposals -/

namespace MLResearch.QFNZeroULPMTPDraftDietAndSuffix

open Finset

/-! ## A. Prefix-dependent transactions and one-step maximal coupling -/

/-- A committed row contains the deterministic target choice and all its native score words. -/
abbrev Row := ℕ × List UInt32

/-- The caller supplies one exact target decoder, including its argmax tie rule. -/
abbrev Target := List ℕ → Row

/-- Serial target execution for a fixed number of emissions. -/
def serial (t : Target) (s : List ℕ) : ℕ → List Row
  | 0 => []
  | n + 1 => t s :: serial t (s ++ [(t s).1]) n

/-- Stop counting at the first disagreement with the target on the evolving prefix. -/
def matched (t : Target) (s : List ℕ) : List ℕ → List ℕ
  | [] => []
  | d :: ds => if d = (t s).1 then d :: matched t (s ++ [d]) ds else []

/-- Emit accepted target rows followed by a correction, or a bonus after full acceptance. -/
def verifyGreedy (t : Target) (s : List ℕ) : List ℕ → List Row
  | [] => [t s]
  | d :: ds => if d = (t s).1 then t s :: verifyGreedy t (s ++ [d]) ds else [t s]

/-- The matches form an initial segment and the first remaining proposal, if any, disagrees. -/
theorem longest_matching_prefix (t : Target) (s ds : List ℕ) :
    ∃ tail, ds = matched t s ds ++ tail ∧
      ∀ d rest, tail = d :: rest → d ≠ (t (s ++ matched t s ds)).1 := by
  induction ds generalizing s with
  | nil => exact ⟨[], rfl, by simp⟩
  | cons d ds ih =>
    by_cases h : d = (t s).1
    · obtain ⟨tail, he, hm⟩ := ih (s ++ [d])
      exact ⟨tail, by simpa [matched, h] using congrArg (List.cons d) he,
        by simpa [matched, h, List.append_assoc] using hm⟩
    · exact ⟨d :: ds, by simp [matched, h], by simp [matched, h]⟩

/-- Token projection gives precisely the matching drafts plus the exact next target ID. -/
theorem correction_transaction (t : Target) (s ds : List ℕ) :
    (verifyGreedy t s ds).map Prod.fst =
      matched t s ds ++ [(t (s ++ matched t s ds)).1] := by
  induction ds generalizing s with
  | nil => simp [verifyGreedy, matched]
  | cons d ds ih =>
    by_cases h : d = (t s).1
    · simp only [verifyGreedy, matched, ite_eq_left h, List.map_cons, List.cons_append]
      rw [ih, ← h, List.append_assoc, List.singleton_append]
    · simp [verifyGreedy, matched, h]

/-- Induction over accepted hops equates every ID and every word, including the last row. -/
theorem strong_prefix_equivalence (t : Target) (s ds : List ℕ) :
    verifyGreedy t s ds = serial t s ((matched t s ds).length + 1) := by
  suffices ∀ (a : ℕ) (start proposals : List ℕ), (matched t start proposals).length = a →
      verifyGreedy t start proposals = serial t start (a+1) from this _ s ds rfl
  intro a
  induction a with
  | zero =>
    intro start proposals ha
    cases proposals with
    | nil => rfl
    | cons d rest =>
      by_cases hd : d = (t start).1
      · simp [matched, hd] at ha
      · simp [verifyGreedy, hd, serial]
  | succ a ih =>
    intro start proposals ha
    cases proposals with
    | nil => simp [matched] at ha
    | cons d rest =>
      by_cases hd : d = (t start).1
      · simp [matched, hd] at ha
        rw [verifyGreedy, ite_eq_left hd, serial, hd, ih _ _ ha]
      · simp [matched, hd] at ha

/-- A sequence of transactions commits each prefix before processing the next proposal list. -/
def transactions (t : Target) (s : List ℕ) : List (List ℕ) → List Row
  | [] => []
  | ds :: rest =>
    let rows := verifyGreedy t s ds
    rows ++ transactions t (s ++ rows.map Prod.fst) rest

/-- Serial runs compose at their committed prefix. -/
private theorem serial_append (t : Target) (s : List ℕ) (a b : ℕ) :
    serial t s a ++ serial t (s ++ (serial t s a).map Prod.fst) b = serial t s (a+b) := by
  induction a generalizing s with
  | zero => simp [serial]
  | succ a ih => simpa [serial, Nat.succ_add, List.append_assoc] using
      (congrArg (List.cons (t s)) (ih (s ++ [(t s).1])))

/-- Arbitrarily many transactions concatenate to a serial run of their committed length. -/
theorem schedule_invariance (t : Target) (s : List ℕ) (batches : List (List ℕ)) :
    ∃ n, transactions t s batches = serial t s n := by
  induction batches generalizing s with
  | nil => exact ⟨0, rfl⟩
  | cons ds rest ih =>
    obtain ⟨n, hn⟩ := ih (s ++ (verifyGreedy t s ds).map Prod.fst)
    exact ⟨_, by rw [transactions, hn, strong_prefix_equivalence, serial_append]⟩

/-- A finite vocabulary law with nonnegative coordinates summing to one. -/
structure Law (ι : Type*) [Fintype ι] where
  /-- Probability of each global token. -/
  mass : ι → ℝ
  /-- Each coordinate is nonnegative. -/
  nonneg : ∀ i, 0 ≤ mass i
  /-- Total mass over the full vocabulary. -/
  total : ∑ i, mass i = 1

variable {ι : Type*} [Fintype ι]

/-- Total probability of accepting the proposal. -/
noncomputable def overlap (p q : Law ι) := ∑ i, min (p.mass i) (q.mass i)

/-- Unnormalized rejection mass at a token. -/
noncomputable def deficit (p q : Law ι) (i : ι) := max (p.mass i - q.mass i) 0

/-- Drawing from q and thinning by min(1,p/q) delivers the coordinatewise overlap. -/
theorem accepted_mass (p q : Law ι) (i : ι) :
    q.mass i * min 1 (p.mass i / q.mass i) = min (p.mass i) (q.mass i) := by
  rcases (q.nonneg i).eq_or_lt with hz | h
  · simp [← hz, min_eq_right (p.nonneg i)]
  · rw [mul_min_of_nonneg _ _ h.le, mul_one, mul_div_cancel₀ _ h.ne', min_comm]

/-- Split target mass into its common part and its deficit. -/
private theorem mass_split (p q : Law ι) (i : ι) :
    deficit p q i = p.mass i - min (p.mass i) (q.mass i) := by
  unfold deficit
  rcases le_total (p.mass i) (q.mass i) with h | h
  · simp [min_eq_left h, max_eq_right (sub_nonpos.mpr h)]
  · simp [min_eq_right h, max_eq_left (sub_nonneg.mpr h)]

/-- Rejection probability equals the sum of all residual numerators. -/
theorem residual_normalizer (p q : Law ι) : ∑ i, deficit p q i = 1 - overlap p q := by
  simp only [mass_split, sum_sub_distrib, p.total, overlap]

/-- Accepted and residual branches reproduce the exact target, including unit overlap. -/
theorem stochastic_marginal (p q : Law ι) (i : ι) :
    q.mass i * min 1 (p.mass i / q.mass i) +
      (1 - overlap p q) * (deficit p q i / (1 - overlap p q)) = p.mass i := by
  rw [accepted_mass]
  by_cases hz : 1 - overlap p q = 0
  · have hall := (sum_eq_zero_iff_of_nonneg (fun j (_ : j ∈ univ) =>
        (le_max_right (p.mass j - q.mass j) 0))).mp ((residual_normalizer p q).trans hz)
    have hi := hall i (mem_univ i)
    change deficit p q i = 0 at hi
    rw [mass_split] at hi
    rw [hz, zero_mul, add_zero, ← sub_eq_zero.mp hi]
  · rw [mul_div_cancel₀ _ hz, mass_split]
    ring

/-! ## B. Stored weight bytes, survival and the throughput threshold -/

/-- Q32 payload including scale bytes, for aligned projection dimensions. -/
def packed32 (elems blockBytes : ℕ) := elems / 32 * blockBytes

/-- Balanced sharding of routed, shared and attention matrices. Other operands replicate. -/
def blockBytes (tp active b : ℕ) :=
  (packed32 (3 * 2560 * 640 * active + 3 * 2560 * 640 + 2560 * (512+6144+12288+512)) b) / tp +
  packed32 (6 * 10240 * 320 + 2 * 10240 * 4 + 5120 * 2560) b + 8707072

/-- Six TP1 groups include their local norms and gates, with three expert matrices per ID. -/
theorem active_tensor_ledger :
    packed32 (3*2560*640*10) 34 = 52224000 ∧
    packed32 (3*2560*640) 34 + 10240 = 5232640 ∧
    packed32 (2560*(512+6144+12288+512)) 34 + 2048 = 52922368 ∧
    packed32 (6*10240*320 + 2*10240*4) 34 + 3*40960 = 21099520 ∧
    packed32 (5120*2560) 34 + (2560+10240)*4 = 13977600 ∧
    2560*512*4 + 2560*(128+512)*2 + 2*128*4 = 8520704 := by decide

/-- The audited Q6_K and the profiled Q8_0 heads have different block widths. -/
theorem full_head_ledger :
    248320 * (2560 / 256 * 210) = 521472000 ∧
    248320 * packed32 2560 34 = 675430400 ∧ 521472000 / 2 = 260736000 ∧
    248320 * packed32 2560 18 = 357580800 ∧
    248320 * (2560 / 64 * 18) = 178790400 := by decide

/-- Per-rank cold reads over fifteen hops exceed 2.5 times the nominal 2.11 GB verifier bank. -/
theorem fifteen_hop_ledger :
    blockBytes 1 10 34 = 153976832 ∧ blockBytes 2 10 34 = 98793472 ∧
    blockBytes 4 10 34 = 71201792 ∧ 15 * 260736000 = 3911040000 ∧
    15 * blockBytes 2 10 34 = 1481902080 ∧
    15 * (260736000 + blockBytes 2 10 34) = 5392942080 ∧
    5 * 2110000000 < 2 * (15 * (260736000 + blockBytes 2 10 34)) := by decide

/-- Shortlist traffic scales with distinct rows. Routed bytes saved scale with removed experts. -/
theorem shortlist_and_pruning (v s row : ℝ) (hs : 0 < s) (hr : 0 < row)
    (k : ℕ) (hk : k ≤ 10) :
    (v*row)/(s*row) = v/s ∧ (248320:ℝ)/32768 = 485/64 ∧
    blockBytes 2 6 18 = 50870272 ∧ blockBytes 2 4 18 = 48105472 ∧
    packed32 (3*2560*640*10) 34 - packed32 (3*2560*640*k) 34 = (10-k)*5222400 := by
  refine ⟨by field_simp, by norm_num, by decide, by decide, ?_⟩
  interval_cases k <;> decide

/-- Condition on the first proposal: rejection emits one, acceptance emits one and continues. -/
noncomputable def emission (p : ℝ) : ℕ → ℝ
  | 0 => 1
  | d+1 => (1-p) + p*(1 + emission p d)

/-- One guaranteed target emission and constant conditional hop acceptance give the finite quotient. -/
theorem geometric_emission (p : ℝ) (d : ℕ) (h : p < 1) :
    emission p d = (1 - p^(d+1))/(1-p) := by
  have hn := sub_ne_zero.mpr h.ne'
  induction d with
  | zero => simp [emission, hn]
  | succ d ih =>
    rw [emission, ih, pow_succ p (d+1)]
    field_simp
    ring

/-- A cheaper transaction wins exactly when emission retention exceeds time retention. -/
theorem throughput_break_even (e e' t t' : ℝ) (he : 0 < e) (ht : 0 < t) (ht' : 0 < t') :
    e/t < e'/t' ↔ t'/t < e'/e := by
  rw [div_lt_div_iff₀ ht ht', div_lt_div_iff₀ ht he, mul_comm t' e]

/-- Equivalently the fractional loss of tokens must be below the fractional saving of time. -/
theorem fractional_loss_budget (e e' t t' : ℝ) (he : 0 < e) (ht : 0 < t) (ht' : 0 < t') :
    e/t < e'/t' ↔ (e-e')/e < (t-t')/t := by
  rw [throughput_break_even e e' t t' he ht ht', sub_div, sub_div, div_self he.ne', div_self ht.ne']
  exact sub_lt_sub_iff_left _ |>.symm

/-! ## C. Suffix lookup before neural fallback -/

/-- Probe once and invoke the delayed neural branch only on a lookup miss. -/
def dispatch (hit : Option ℕ) (neural : Unit → ℕ) (cs cn : ℚ) : ℕ × ℚ :=
  match hit with
  | some d => (d, cs)
  | none => (neural (), cs+cn)

/-- A hit forwards its proposed ID while a miss pays for both operations. -/
theorem hybrid_dispatch (d : ℕ) (nn : Unit → ℕ) (cs cn : ℚ) :
    dispatch (some d) nn cs cn = (d,cs) ∧ dispatch none nn cs cn = (nn (),cs+cn) :=
  ⟨rfl,rfl⟩

/-- Total expectation with hit probability h, charging the probe on both branches. -/
theorem hybrid_expected_cost (h cs cn : ℝ) :
    h*cs + (1-h)*(cs+cn) = cs + (1-h)*cn := by ring

/-- Conditional hit and miss precisions give the hybrid acceptance and its change from pn. -/
theorem hybrid_acceptance (h ps pn : ℝ) : h*ps + (1-h)*pn = pn + h*(ps-pn) := by ring

/-- The expected saving is strictly positive exactly when avoided neural cost pays for probing. -/
theorem hybrid_cheaper (h cs cn : ℝ) : cs + (1-h)*cn < cn ↔ cs < h*cn := by
  constructor <;> intro h' <;> linarith

/-- For unchanged other reward and time, compare marginal reward with time at the old rate. -/
theorem acceptance_cost_switch (reward time ps pn cs cn rate : ℝ)
    (hold : reward + pn = rate*(time+cn)) (ht : 0 < time+cs) :
    rate < (reward+ps)/(time+cs) ↔ ps-pn > -rate*(cn-cs) := by
  rw [lt_div_iff₀ ht]
  constructor <;> intro h <;> nlinarith

/-- At a half-millisecond neural cost, losing 0.02 expected token can still improve the rate. -/
theorem lower_precision_win :
    (0.78:ℝ) < 0.80 ∧ ((1:ℝ)+0.80)/(10+0.50) < (1+0.78)/(10+0.01) := by norm_num

/-- Replacing m of d hops at equal emission saves m*c and yields this exact rate multiplier. -/
theorem free_suffix_speedup (d m : ℕ) (hm : m ≤ d) (hp : 0 < m)
    (v c e : ℝ) (hv : 0 < v) (hc : 0 < c) (he : 0 < e) :
    v+d*c - (v+(d-m:ℕ)*c) = m*c ∧
    (e/(v+(d-m:ℕ)*c))/(e/(v+d*c)) = (v+d*c)/(v+(d-m:ℕ)*c) ∧
    e/(v+d*c) < e/(v+(d-m:ℕ)*c) := by
  have hn : 0 < v+(d-m:ℕ)*c := by positivity
  have ho : 0 < v+d*c := by positivity
  rw [Nat.cast_sub hm] at hn ⊢
  refine ⟨by ring, by field_simp, ?_⟩
  rw [div_lt_div_iff₀ ho hn]
  exact mul_lt_mul_of_pos_left (by nlinarith [mul_pos (Nat.cast_pos.mpr hp : (0:ℝ) < m) hc]) he

/-! ## D. Coverage loss, ambiguous matches and missing residual mass -/

/-- Nonnegative constant-acceptance chains have positive yield and are strictly ordered at depth ≥ 1. -/
private theorem chain_order (x y : ℝ) (hx : 0 ≤ x) (hxy : x < y) (d : ℕ) :
    0 < emission x d ∧ emission x d ≤ emission y d ∧ emission x (d+1) < emission y (d+1) := by
  have extend (n : ℕ) (hp : 0 < emission x n) (hle : emission x n ≤ emission y n) :
      emission x (n+1) < emission y (n+1) := by
    have hh := (mul_lt_mul_of_pos_right hxy hp).trans_le
      (mul_le_mul_of_nonneg_left hle (hx.trans hxy.le))
    simp only [emission]
    linarith
  induction d with
  | zero => exact ⟨zero_lt_one, le_rfl, extend 0 zero_lt_one le_rfl⟩
  | succ d ih =>
    have hp : 0 < emission x (d+1) := by
      rw [emission]
      nlinarith [mul_nonneg hx ih.1.le]
    exact ⟨hp, ih.2.2.le, extend (d+1) hp ih.2.2.le⟩

/-- Conditional coverage gives the surviving joint mass. Losing coverage lowers every positive-depth yield. -/
theorem conditional_coverage (p : Law ι) (correct covered : Finset ι)
    (positive : 0 < ∑ i ∈ correct, p.mass i) :
    let base := ∑ i ∈ correct, p.mass i
    let joint := open scoped Classical in ∑ i ∈ correct ∩ covered, p.mass i
    joint = base * (joint/base) ∧
      (joint/base < 1 → ∀ d, emission joint (d+1) < emission base (d+1)) := by
  dsimp
  refine ⟨(mul_div_cancel₀ _ positive.ne').symm, ?_⟩
  intro h d
  have hlt := (div_lt_one positive).mp h
  exact (chain_order _ _ (sum_nonneg (fun i _ => p.nonneg i)) hlt d).2.2

/-- At half coverage the depth-15 chain loses between 65.6 and 65.8 percent of emissions. -/
theorem shortlist_collapse :
    4.859 < emission 0.8 15 ∧ emission 0.8 15 < 4.860 ∧
    1.666 < emission (0.8*0.5) 15 ∧ emission (0.8*0.5) 15 < 1.667 ∧
    0.342 < emission (0.8*0.5) 15 / emission 0.8 15 ∧
    emission (0.8*0.5) 15 / emission 0.8 15 < 0.344 := by
  rw [geometric_emission _ _ (by norm_num), geometric_emission _ _ (by norm_num)]
  norm_num

/-- Even pricing the smaller head linearly, its 242.5-fold byte cut loses end-to-end. -/
theorem tiny_head_loses :
    (248320:ℝ)/1024 = 242.5 ∧
    emission (0.8*0.5) 15 / (24.22-4.521+4.521*1024/248320) < emission 0.8 15 / 24.22 := by
  rw [geometric_emission _ _ (by norm_num), geometric_emission _ _ (by norm_num)]
  norm_num

/-- A one-hop suffix with lower precision loses when its excess verifier burden exceeds savings. -/
theorem suffix_trap (v cs cn ps pn : ℝ) (hs : 0 < v+cs) (hn : 0 < v+cn) :
    (1+ps)/(v+cs) < (1+pn)/(v+cn) ↔ v*(pn-ps) > cn*(1+ps)-cs*(1+pn) := by
  rw [div_lt_div_iff₀ hs hn]
  constructor <;> intro h <;> nlinarith

/-- One-symbol ambiguity at 20 percent precision loses even with a free lookup. -/
theorem one_symbol_slowdown : (1+(0.20:ℝ))/16.11 < (1+0.80)/(16.11+0.50) := by norm_num

/-- A missing positive target coordinate forces at least its mass into the rejection branch. -/
theorem missing_support_bound (p q : Law ι) (v : ι) (hz : q.mass v = 0) :
    overlap p q ≤ 1 - p.mass v := by
  have h := single_le_sum (f := deficit p q) (fun i _ => le_max_right (p.mass i-q.mass i) 0)
    (mem_univ v)
  rw [residual_normalizer] at h
  simpa [deficit, hz, max_eq_left (p.nonneg v)] using (show overlap p q ≤ 1 - deficit p q v by
    linarith)

/-- Erasing that residual coordinate leaves a subprobability law of mass exactly 1-p(v). -/
theorem omitted_residual_mass [DecidableEq ι] (p q : Law ι) (v : ι)
    (hz : q.mass v = 0) (hp : 0 < p.mass v) :
    overlap p q + ∑ i ∈ univ.erase v, deficit p q i = 1 - p.mass v ∧
    1 - p.mass v < 1 := by
  have h := sum_erase_add univ (deficit p q) (mem_univ v)
  rw [residual_normalizer, show deficit p q v = p.mass v by
    simp [deficit, hz, max_eq_left hp.le]] at h
  constructor <;> linarith

end MLResearch.QFNZeroULPMTPDraftDietAndSuffix
