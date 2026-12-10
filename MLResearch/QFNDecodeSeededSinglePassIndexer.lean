/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import Mathlib.Data.Finset.Sort
import Mathlib.Data.Prod.Lex
import Mathlib.Tactic

/-! # Track 74. Exact seeded streaming selection

Smaller keys rank first. Instantiate the universe with the image of the valid IDs
under their native score/ID keys. The integer score is an order code for a finite
binary32 value. Output words are retrieved by ID, independently of comparison.
All traffic identities count specified payload transfers.
-/

namespace MLResearch.QFNDecodeSeededSinglePassIndexer

open Finset

/-- Ascending lexicographic order on negated score code and global pool ID. -/
abbrev Key := ℤ ×ₗ ℕ

/-- Ranking key for a native score code and global pool ID. -/
def key (s : ℤ) (p : ℕ) : Key := toLex (-s, p)

/-- Inclusive prefix through a candidate cutoff, in best-first order. -/
def through {α : Type*} [LinearOrder α] (u : Finset α) (t : α) := u.filter (· ≤ t)

/-- A member of exact one-based rank k. -/
def IsCut {α : Type*} [LinearOrder α] (u : Finset α) (k : ℕ) (t : α) : Prop :=
  t ∈ u ∧ (through u t).card = k

/-- Rank selection, defined also for short and empty inputs. -/
def winners {α : Type*} [LinearOrder α] (u : Finset α) (k : ℕ) :=
  u.filter (fun p => (through u p).card ≤ k)

/-- Passing records outside the seed, with an optionally different live cutoff at each visit. -/
def passing {α : Type*} [LinearOrder α] (u seed : Finset α) (best live : α → α) :=
  (u \ seed).filter (fun p => best p ≤ live p)

/-- Merge input uses only seed winners and exact survivors. -/
def merged {α : Type*} [LinearOrder α] (u seed : Finset α) (k : ℕ) (best live : α → α) :=
  winners seed k ∪ passing u seed best live

variable {α : Type*} [LinearOrder α] {u seed v : Finset α} {k n : ℕ} {t g q : α}

private lemma prefix_mono (hs : seed ⊆ u) (ht : t ≤ g) : through seed t ⊆ through u g :=
  fun _ hx => mem_filter.mpr ⟨hs (mem_filter.mp hx).1, (mem_filter.mp hx).2.trans ht⟩

private lemma prefix_strict (hg : g ∈ u) (h : t < g) :
    (through u t).card < (through u g).card := by
  apply card_lt_card
  refine Finset.ssubset_iff_subset_ne.mpr ⟨prefix_mono (Subset.rfl) h.le, ?_⟩
  intro he
  have hm : g ∈ through u t := he ▸ mem_filter.mpr ⟨hg, le_rfl⟩
  exact h.not_ge (mem_filter.mp hm).2

private lemma cut_test (hc : IsCut u k t) : t ≤ q ↔ k ≤ (through u q).card := by
  rw [← hc.2]
  constructor
  · intro h
    exact card_le_card (prefix_mono (Subset.rfl) h)
  · exact fun h => le_of_not_gt fun hn => (prefix_strict hc.1 hn).not_ge h

private lemma winners_eq (hc : IsCut u k t) : winners u k = through u t := by
  ext p
  change (p ∈ u.filter _ ↔ p ∈ u.filter _)
  rw [mem_filter, mem_filter, and_congr_right_iff]
  intro hp
  constructor
  · exact fun h => le_of_not_gt fun hn => (prefix_strict hp hn).not_ge (hc.2 ▸ h)
  · intro h
    rw [← hc.2]
    exact card_le_card (prefix_mono (Subset.rfl) h)

-- A. Certified cutoffs and exact output.

/-- Strict precedence splits into descending score and ascending ID on ties. -/
theorem canonical_precedence (a b : ℤ) (i j : ℕ) :
    key a i < key b j ↔ b < a ∨ a = b ∧ i < j := by
  simp [key, Prod.Lex.toLex_lt_toLex]

/-- Every sufficiently large finite seed has an exact cutoff, computed by sorted indexing. -/
theorem sorted_cut (s : Finset α) (h : n < s.card) :
    IsCut s (n+1) (s.orderEmbOfFin rfl ⟨n, h⟩) := by
  let e := s.orderEmbOfFin (k := s.card) rfl
  let f := s.orderEmbOfCardLe (k := n+1) h
  have he : through s (e ⟨n,h⟩) = univ.map f.toEmbedding := by
    ext x
    simp only [through, mem_filter, mem_map, mem_univ, true_and]
    constructor
    · rintro ⟨hx, hle⟩
      obtain ⟨j, hj⟩ := (s.orderIsoOfFin rfl).surjective ⟨x,hx⟩
      have heq : e j = x := congrArg Subtype.val hj
      rw [← heq] at hle
      have hjn : j.val ≤ n := e.le_iff_le.mp hle
      exact ⟨⟨j.val, by omega⟩, heq⟩
    · rintro ⟨j, rfl⟩
      exact ⟨s.orderEmbOfCardLe_mem h j, e.monotone (show j.val ≤ n by omega)⟩
  exact ⟨s.orderEmbOfFin_mem rfl _, by change (through s (e _)).card = _; rw [he]; simp⟩

/-- The global K-th pair precedes or equals the K-th pair of any valid seed. -/
theorem seed_lower_bound (hs : seed ⊆ u) (ht : IsCut seed k t) (hg : IsCut u k g) :
    g ≤ t :=
  cut_test hg |>.mpr (ht.2 ▸ card_le_card (prefix_mono hs (le_refl t)))

/-- Both register rejection cases exclude the pool even when the threshold score ties. -/
theorem tie_safe_prune {U S : Finset Key} {a b hi : ℤ} {i p : ℕ} {G : Key}
    (hs : S ⊆ U) (ht : IsCut S k (key a i)) (hg : IsCut U k G)
    (hb : b ≤ hi) (hd : hi < a ∨ hi = a ∧ i < p) : key b p ∉ winners U k := by
  have hlt : key a i < key b p := (canonical_precedence ..).mpr (by omega)
  rw [winners_eq hg]
  exact fun hm => (lt_of_le_of_lt (seed_lower_bound hs ht hg) hlt).not_ge (mem_filter.mp hm).2

/-- K distinct valid witnesses at or above a live pair certify each online rejection. -/
theorem witnessed_raise (hg : IsCut u k g) {w : Finset α} (hw : w ⊆ through u q)
    (hk : k ≤ w.card) {optimistic p : α} (hb : optimistic ≤ p) (hd : q < optimistic) :
    g ≤ q ∧ p ∉ winners u k := by
  have h := (cut_test hg).2 (hk.trans (card_le_card hw))
  rw [winners_eq hg]
  exact ⟨h, fun hp => (lt_of_le_of_lt h (hd.trans_le hb)).not_ge (mem_filter.mp hp).2⟩

/-- Re-selecting seed winners plus exact passes recovers the exhaustive winner set.
Each visit may use a distinct witnessed threshold, including the initial seed pair. -/
theorem streaming_merge (hs : seed ⊆ u) (ht : IsCut seed k t) (hg : IsCut u k g)
    (best live : α → α) (hb : ∀ p ∈ u \ seed, best p ≤ p)
    (hw : ∀ p ∈ u \ seed, k ≤ (through u (live p)).card) :
    winners (merged u seed k best live) k = winners u k := by
  let m := merged u seed k best live
  have sub : m ⊆ u := by
    intro p hp
    rcases mem_union.mp hp with h | h
    · exact hs (mem_filter.mp h).1
    · exact (mem_sdiff.mp (mem_filter.mp h).1).1
  have he : through m g = through u g := by
    apply Subset.antisymm (prefix_mono sub le_rfl)
    intro p hp
    obtain ⟨hu, hpg⟩ := mem_filter.mp hp
    refine mem_filter.mpr ⟨?_, hpg⟩
    by_cases h : p ∈ seed
    · apply mem_union_left
      rw [winners_eq ht]
      exact mem_filter.mpr ⟨h, hpg.trans (seed_lower_bound hs ht hg)⟩
    · have hd := mem_sdiff.mpr ⟨hu,h⟩
      exact mem_union_right _ (mem_filter.mpr ⟨hd, (hb p hd).trans
        (hpg.trans ((cut_test hg).2 (hw p hd)))⟩)
  have hm : g ∈ through m g := he ▸ mem_filter.mpr ⟨hg.1, le_rfl⟩
  exact (winners_eq (show IsCut m k g from ⟨(mem_filter.mp hm).1, he ▸ hg.2⟩)).trans
    (he.trans (winners_eq hg).symm)

/-- Both ranked native words with IDs and chronological ID lists survive the merge. -/
theorem ordered_word_and_id_parity {U S : Finset Key} {T G : Key} (hs : S ⊆ U)
    (ht : IsCut S k T) (hg : IsCut U k G) (best live : Key → Key)
    (hb : ∀ p ∈ U \ S, best p ≤ p) (hw : ∀ p ∈ U \ S, k ≤ (through U (live p)).card)
    (word : ℕ → Fin (2^32)) :
    let output := fun (w : Finset Key) =>
      (w.sort.map (fun x => (word (ofLex x).2, (ofLex x).2)), (w.image (fun x => (ofLex x).2)).sort)
    output (winners (merged U S k best live) k) = output (winners U k) := by
  rw [streaming_merge hs ht hg best live hb hw]

-- B. Rank, overlap and refinement counts.

/-- The seed rank is K plus the missed winners plus the unseeded nonwinners above the cut. -/
theorem overlap_rank_identity (hs : seed ⊆ u) (ht : IsCut seed k t) (hg : IsCut u k g) :
    (through u t).card = k + (k - (seed ∩ winners u k).card) +
      ((through u t \ seed) \ winners u k).card := by
  rw [winners_eq hg]
  have sub := prefix_mono (show u ⊆ u from Subset.rfl) (seed_lower_bound hs ht hg)
  have e₁ : through u t ∩ seed = through seed t := by ext; simp [through]; grind
  have e₂ : (through u t \ seed) ∩ through u g = through u g \ seed := by ext; grind
  have h₁ := card_sdiff_add_card_inter (through u t) seed
  have h₂ := card_sdiff_add_card_inter (through u t \ seed) (through u g)
  have h₃ := card_sdiff_add_card_inter (through u g) seed
  rw [e₁, ht.2] at h₁
  rw [e₂] at h₂
  rw [inter_comm, hg.2] at h₃
  omega

/-- On zero-based global ranks the bottom d dropped seeds start at I-d.
The last seed has one-based rank I for every feasible positive d. -/
theorem bottom_block_rank (I o d : ℕ) (hd : 0 < d) (room : o+d ≤ I-d) :
    let S := range o ∪ Ico (I-d) I
    S.card = o+d ∧ (S ∩ range (o+d)).card = o ∧ I-d ∈ S ∧ IsCut S (o+d) (I-1) ∧
      IsCut (range I) I (I-1) := by
  dsimp only
  have dis : Disjoint (range o) (Ico (I-d) I) := by
    simp only [Finset.disjoint_left, mem_range, mem_Ico]; omega
  have size : (range o ∪ Ico (I-d) I).card = o+d := by
    rw [card_union_of_disjoint dis, card_range, Nat.card_Ico]; omega
  have overlap : (range o ∪ Ico (I-d) I) ∩ range (o+d) = range o := by
    ext; simp only [mem_inter, mem_union, mem_range, mem_Ico]; omega
  have allS : through (range o ∪ Ico (I-d) I) (I-1) = range o ∪ Ico (I-d) I := by
    apply filter_eq_self.mpr
    simp only [mem_union, mem_range, mem_Ico]; omega
  have allU : through (range I) (I-1) = range I := by
    apply filter_eq_self.mpr
    simp only [mem_range]; omega
  refine ⟨size, by rw [overlap, card_range], mem_union_right _ (mem_Ico.mpr ⟨le_rfl, by omega⟩),
    ⟨mem_union_right _ (mem_Ico.mpr ⟨by omega, by omega⟩), by rw [allS, size]⟩,
    ⟨mem_range.mpr (by omega), by rw [allU, card_range]⟩⟩

/-- For K+r seeds, capture of at least K true top-R pools is necessary and sufficient. -/
theorem topR_capture (hs : seed ⊆ u) (ht : IsCut seed k t) {R : ℕ} (hr : IsCut u R q) :
    t ≤ q ↔ k ≤ (seed ∩ winners u R).card := by
  rw [cut_test ht, winners_eq hr]
  have he : seed ∩ through u q = through seed q := by ext; simp [through]; grind
  rw [he]

/-- Enlarging the seed improves its pair cutoff and shrinks the set of streaming passes. -/
theorem seed_enlargement {s' : Finset α} (h : seed ⊆ s') (ht : IsCut seed k t)
    (hq : IsCut s' k q) (best : α → α) : q ≤ t ∧
    passing u s' best (fun _ => q) ⊆ passing u seed best (fun _ => t) := by
  have hqt := seed_lower_bound h ht hq
  refine ⟨hqt, fun p hp => ?_⟩
  obtain ⟨hd, hb⟩ := mem_filter.mp hp
  obtain ⟨hu,hn⟩ := mem_sdiff.mp hd
  exact mem_filter.mpr ⟨mem_sdiff.mpr ⟨hu, fun hs => hn (h hs)⟩, hb.trans hqt⟩

omit [LinearOrder α] in
/-- Excess passes are exactly the half-open band between cutoffs.
Use canonical keys for tie-aware counts or scalar keys for score-only screening. -/
theorem excess_refinements {β : Type*} [LinearOrder β] (rest : Finset α) (hi : α → β)
    {strong weak : β} (h : strong ≤ weak) :
    (rest.filter (fun p => hi p ≤ weak)).card = (rest.filter (fun p => hi p ≤ strong)).card +
      (rest.filter (fun p => strong < hi p ∧ hi p ≤ weak)).card := by
  have e := card_filter_add_card_filter_not (s := rest.filter (fun p => hi p ≤ weak)) (fun p => hi p ≤ strong)
  rw [filter_filter, filter_filter] at e
  convert e.symm using 2 <;> congr 1 <;> ext <;> simp <;> grind

/-- FP32 key reads break even exactly when added seeds cost at most the avoided refinements. -/
theorem native_read_break_even (s r new saved : ℕ) :
    512*(s+r+new) ≤ 512*(s+(new+saved)) ↔ r ≤ saved := by omega

/-- Including skipped Q8 records and eight bytes per avoided emit changes the byte break-even. -/
theorem payload_break_even (s r rem new saved : ℕ) :
    512*(s+r) + 136*rem + 520*new ≤ 512*s + 136*(rem+r) + 520*(new+saved) ↔
      376*r ≤ 520*saved := by omega

-- C. Logical payloads, launch count and fail-closed dispatch.

/-- Four-pass payload with a single materialization and consumption per row. -/
def fourBytes (pools rows hist ref : ℕ) := 136*pools + 2*rows*pools*4 + hist + 512*ref

/-- Seeded payload with aggregate native reads and emitted (word,ID) pairs. -/
def oneBytes (seedReads q8Loads ref emits : ℕ) := 512*seedReads + 136*q8Loads + 512*ref + 8*emits

/-- Balanced comparison avoids natural-number subtraction when streaming costs more. -/
theorem traffic_balance (s rem hist oldRef newRef : ℕ) :
    fourBytes (s+rem) 1 hist oldRef + 376*s + 520*newRef =
      oneBytes s rem newRef newRef + 8*(s+rem) + hist + 512*oldRef := by
  unfold fourBytes oneBytes
  ring

/-- The separated dense score and histogram terms vanish for every batch size. -/
theorem eliminated_scratch (I M hist ref : ℕ) :
    fourBytes I M hist ref - (136*I + 512*ref) = 2*M*I*4 + hist ∧
    2*1*16384*4 = 131072 := by
  unfold fourBytes
  omega

/-- Fusing screen, histogram, refine and select saves three launches per successful layer. -/
theorem launch_budget (layers : ℕ) : 4*layers - layers = 3*layers ∧ 4*12-12 = 36 := by omega

/-- A record needed by any row is fetched once. The exact per-row charge is rational. -/
theorem shared_mtp_bytes (loads M : ℕ) (hM : 0 < M) (other : ℚ) :
    (136*(loads : ℚ) + (M : ℚ)*other)/M = 136*loads/M + other ∧
      (136*(loads : ℚ))/(16 : ℚ) = (17/2)*(loads : ℚ) := by
  have hm : (M : ℚ) ≠ 0 := by exact_mod_cast hM.ne'
  constructor
  · field_simp
  · ring

/-- Audited hundredths of a microsecond satisfy both sub-doubling tests.
The 64K bank transfer at 800000 bytes per microsecond is exactly 2.78528 µs. -/
theorem dual_gpu_baseline :
    16290 < 2*8557 ∧ 7110 < 2*3710 ∧ 136*16384 = 2228224 ∧
      (2228224 : ℚ)/800000 = 2.78528 := by norm_num

/-- Exact second pass emits all keys through the first pass's native K-th pair. -/
theorem replay_exact (hg : IsCut u k g) : through u g = winners u k := (winners_eq hg).symm

/-- A bounded append is valid up to and including capacity. On overflow discard the
partial buffer and emit the entire exact replay prefix, preserving every winner. -/
theorem fail_closed (hs : seed ⊆ u) (ht : IsCut seed k t) (hg : IsCut u k g)
    (best live : α → α) (hb : ∀ p ∈ u \ seed, best p ≤ p)
    (hw : ∀ p ∈ u \ seed, k ≤ (through u (live p)).card) (cap : ℕ) :
    (if (passing u seed best live).card ≤ cap then winners (merged u seed k best live) k
     else through u g) = winners u k := by
  split
  · exact streaming_merge hs ht hg best live hb hw
  · exact replay_exact hg

-- D. Topic shifts and native word boundaries.

/-- A constant-score block of globally identified pools. -/
def block (s : ℤ) (ids : Finset ℕ) : Finset Key :=
  ids.map ⟨key s, fun _ _ h => congrArg (fun x => (ofLex x).2) h⟩

private lemma mem_block {s : ℤ} {ids : Finset ℕ} {x : Key} :
    x ∈ block s ids ↔ ∃ i ∈ ids, key s i = x := by
  exact mem_map

private lemma shift_seed_cut (n : ℕ) : IsCut (block 0 (range (n+1))) (n+1) (key 0 n) := by
  refine ⟨mem_block.mpr ⟨n, by simp, rfl⟩, ?_⟩
  have he : through (block 0 (range (n+1))) (key 0 n) = block 0 (range (n+1)) := by
    apply filter_eq_self.mpr
    intro x hx
    obtain ⟨i,hi,rfl⟩ := mem_block.mp hx
    simp only [mem_range] at hi
    simp [key, Prod.Lex.toLex_le_toLex, Nat.le_of_lt_succ hi]
  rw [he]
  simp [block]

private lemma high_before_zero (i j : ℕ) : key 1 i < key 0 j :=
  (canonical_precedence ..).mpr (Or.inl (by decide))

/-- After a shift from n+1 zero seeds to positive unseeded scores even exact upper
bounds pass every remaining record. The seed cutoff is exactly score zero. -/
theorem topic_shift_passes (n : ℕ) (ids : Finset ℕ) :
    let S := block 0 (range (n+1))
    let H := block 1 ids
    IsCut S (n+1) (key 0 n) ∧ passing (S ∪ H) S id (fun _ => key 0 n) = H := by
  refine ⟨shift_seed_cut n, ?_⟩
  ext x
  constructor
  · intro h
    obtain ⟨hu,hn⟩ := mem_sdiff.mp (mem_filter.mp h).1
    exact (mem_union.mp hu).resolve_left hn
  · intro hx
    obtain ⟨i,hi,rfl⟩ := mem_block.mp hx
    refine mem_filter.mpr ⟨mem_sdiff.mpr ⟨mem_union_right _ hx, ?_⟩, (high_before_zero i n).le⟩
    intro hz
    obtain ⟨j,_,hj⟩ := mem_block.mp hz
    exact (high_before_zero i j).ne hj.symm

/-- With disjoint ID blocks and at least K positive replacements, overlap is zero
and any buffer smaller than the positive block overflows. -/
theorem topic_shift_overflow (n m cap : ℕ) (enough : n+1 ≤ m) (small : cap < m) :
    let S := block 0 (range (n+1))
    let H := block 1 (Ico (n+1) (n+1+m))
    Disjoint S (winners (S ∪ H) (n+1)) ∧
      cap < (passing (S ∪ H) S id (fun _ => key 0 n)).card := by
  dsimp only
  let H := block 1 (Ico (n+1) (n+1+m))
  have size : H.card = m := by simp [H, block]
  constructor
  · apply Finset.disjoint_left.mpr
    intro x hx hw
    obtain ⟨i,_,rfl⟩ := mem_block.mp hx
    have sub : H ⊂ through (block 0 (range (n+1)) ∪ H) (key 0 i) := by
      apply Finset.ssubset_iff_subset_ne.mpr
      constructor
      · intro p hp
        obtain ⟨j,_,rfl⟩ := mem_block.mp hp
        exact mem_filter.mpr ⟨mem_union_right _ hp, (high_before_zero j i).le⟩
      · intro eq
        have h : key 0 i ∈ H := eq ▸ mem_filter.mpr ⟨mem_union_left _ hx, le_rfl⟩
        obtain ⟨j,_,hj⟩ := mem_block.mp h
        exact (high_before_zero j i).ne hj
    have hh := card_lt_card sub
    rw [size] at hh
    exact (enough.trans_lt hh).not_ge (mem_filter.mp hw).2
  · rw [(topic_shift_passes n _).2, size]
    exact small

/-- Silently dropping a later passing record can change the exact selected ID. -/
theorem truncated_stream_loses :
    let a := key 0 0
    let b := key 1 1
    let c := key 2 2
    winners {a,b} 1 = {b} ∧ winners {a,b,c} 1 = {c} := by decide

/-- One overestimated seed center rejects the actual exhaustive winner even with an exact hi. -/
theorem center_seed_obstruction :
    key 3 0 < key 2 1 ∧ winners {key 1 0, key 2 1} 1 = {key 2 1} ∧
    winners (merged {key 1 0, key 2 1} {key 1 0} 1 id (fun _ => key 3 0)) 1 =
      {key 1 0} := by decide

/-- Conservative lower scores can witness a cut when their exact keys are at least as good. -/
theorem certified_seed_lower_scores (hg : IsCut u k g) (hw : seed ⊆ u)
    (pessimistic : α → α) (bound : ∀ p ∈ seed, p ≤ pessimistic p)
    (count : k ≤ (seed.filter (fun p => pessimistic p ≤ q)).card) : g ≤ q := by
  apply (cut_test hg).2 (count.trans (card_le_card ?_))
  intro p hp
  obtain ⟨hs, hq⟩ := mem_filter.mp hp
  exact mem_filter.mpr ⟨hw hs, (bound p hs).trans hq⟩

/-- Finite IEEE binary32 sign-magnitude bits mapped to a monotone integer score code. -/
def scoreCode (word : ℕ) : ℤ :=
  if word < 2^31 then word else -((word - 2^31 : ℕ) : ℤ)

/-- Signed zeros compare equally. A streamed lower ID wins the tie against a positive-zero seed. -/
theorem signed_zero_merge :
    let a := key (scoreCode 0x80000000) 3
    let b := key (scoreCode 0x00000000) 9
    scoreCode 0x80000000 = scoreCode 0 ∧
      winners (merged {a,b} {b} 1 id (fun _ => b)) 1 = {a} := by decide

/-- Inside the binade [4,8), the ULP is 2^-21. Measured in those ULPs,
two interior offsets round to the same native word and the smaller streamed ID wins. -/
theorem sub_ulp_merge :
    let w : ℕ := 0x40e74af7
    let lower := ⌊(w : ℚ) - 45215/100000 + 1/2⌋
    let upper := ⌊(w : ℚ) + 45215/100000 + 1/2⌋
    let a := key (scoreCode lower.toNat) 24896
    let b := key (scoreCode upper.toNat) 30858
    lower = (w : ℤ) ∧ upper = (w : ℤ) ∧
      winners (merged {a,b} {b} 1 id (fun _ => b)) 1 = {a} := by
  dsimp only
  have hl : ⌊(0x40e74af7 : ℚ) - 45215/100000 + 1/2⌋ = (0x40e74af7 : ℤ) := by norm_num
  have hu : ⌊(0x40e74af7 : ℚ) + 45215/100000 + 1/2⌋ = (0x40e74af7 : ℤ) := by norm_num
  norm_num only [Nat.cast_ofNat, hl, hu]
  decide

end MLResearch.QFNDecodeSeededSinglePassIndexer
