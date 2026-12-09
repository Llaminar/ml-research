/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.QFNMoEHotSetCachingAndBookendSchedule
import Mathlib.Data.Fintype.Sort
import Mathlib.Algebra.Order.Floor.Div

/-! # Startup GDN layout, expert residency and symmetric tensor parallelism

Cache-line counts below are for one aligned access contained in one distinct line per format.
Hit mass counts dispatched expert slots. TP widths count complete physical blocks, including
padding of the last source block when necessary.
-/

namespace MLResearch.QFNStartupGDNLayoutAndRouterSeeding

open Finset
open scoped RealInnerProductSpace
open MoEPrefetchAndExactSuperaccumulators (isTopK)

section Heads

/-- The two stable runs form one physical index space. The right run begins at the left count. -/
theorem contiguous_layout {H : ℕ} (half : Finset (Fin H)) :
    ∃ p : Fin (half.card + halfᶜ.card) ≃ Fin H,
      (∀ i : Fin half.card, p (Fin.castAdd halfᶜ.card i) ∈ half) ∧
      (∀ i : Fin halfᶜ.card, p (Fin.natAdd half.card i) ∉ half) := by
  refine ⟨finSumFinEquiv.symm.trans (finSumEquivOfFinset rfl rfl), ?_, ?_⟩
  · intro i
    simp
  · intro i
    simpa using mem_compl.mp (halfᶜ.orderEmbOfFin_mem rfl i)

/-- A token scan with head-local state. A state may include recurrence and convolution history. -/
def headScan {I S : Type*} (initial : I → S) (update : ℕ → I → S → S) : ℕ → I → S
  | 0 => initial
  | n + 1 => fun i => update n i (headScan initial update n i)

/-- Gathering every head-local slice and the shared-key owner commutes with every step of the
scan and preserves every real output coordinate. QK and VZ are the two parts of W_QKVZ,
ab comes from W_αβ, conv carries the convolution taps, norm the gated normalization, and
readout the corresponding W_O_gdn columns. Streams may depend on the batch row and token. -/
theorem co_permuted_output {I J K Q V A C N S Y : Type*} [Fintype I] [Fintype J]
    (p : J ≃ I) (owner : I → K) (qk : K → Q) (vz : I → V) (ab : I → A)
    (conv : I → C) (norm : I → N) (state : I → S) (t : ℕ)
    (advance : ℕ → Q → V → A → C → S → S)
    (head : Q → V → N → S → Y) (readout : I → Y → ℝ) :
    let step := fun n i => advance n (qk (owner i)) (vz i) (ab i) (conv i)
    let packedStep := fun n j => advance n (qk ((owner ∘ p) j)) ((vz ∘ p) j)
      ((ab ∘ p) j) ((conv ∘ p) j)
    let logical := headScan state step t
    let packed := headScan (state ∘ p) packedStep t
    packed = logical ∘ p ∧
    (∑ j, readout (p j) (head (qk ((owner ∘ p) j)) ((vz ∘ p) j) ((norm ∘ p) j) (packed j))) =
      ∑ i, readout i (head (qk (owner i)) (vz i) (norm i) (logical i)) := by
  intro step packedStep logical packed
  have states (n : ℕ) : headScan (state ∘ p) packedStep n = (headScan state step n) ∘ p := by
    induction n with
    | zero => rfl
    | succ n ih =>
      funext j
      exact congrArg (step n (p j)) (congrFun ih j)
  have same : packed = logical ∘ p := states t
  refine ⟨same, ?_⟩
  rw [same]
  exact p.sum_comp (fun i => readout i (head (qk (owner i)) (vz i) (norm i) (logical i)))

/-- Each packed owner ID has exactly three physical preimages. Mapping the slow set into
physical slots preserves its cardinality. One byte per physical slot takes 48 bytes. -/
theorem mapped_owners (p : Equiv.Perm (Fin 48)) (slow : Finset (Fin 48)) :
    (∀ k : Fin 16, (univ.filter (fun h : Fin 48 => (p h).val / 3 = k.val)).card = 3) ∧
    (slow.map p.symm.toEmbedding).card = slow.card ∧ Fintype.card (Fin 48) * 1 = 48 := by
  have triples : ∀ k : Fin 16, (univ.filter (fun h : Fin 48 => h.val / 3 = k.val)).card = 3 := by
    decide
  refine ⟨fun k => ?_, card_map .., rfl⟩
  have h := congrArg card (filter_map (s := (univ : Finset (Fin 48))) (f := p.toEmbedding)
    (p := fun h : Fin 48 => h.val / 3 = k.val))
  simpa [Function.comp_def, triples] using h.symm

/-- Active paths and distinct aligned lines agree when each format fits a separate line.
A nonempty uniform warp issues once and a warp containing both formats issues twice. -/
theorem warp_format_lines {L : Type*} (lanes : Finset L) (active : lanes.Nonempty)
    (tag : L → Bool) (line : Bool ↪ ℕ) :
    let paths := lanes.image tag
    (lanes.image (line ∘ tag)).card = paths.card ∧
    (∀ b, (∀ i ∈ lanes, tag i = b) → paths.card = 1) ∧
    (false ∈ paths → true ∈ paths → paths.card = 2) := by
  intro paths
  refine ⟨?_, ?_, ?_⟩
  · rw [← image_image, card_image_of_injective _ line.injective]
  · intro b uniform
    obtain ⟨i, hi⟩ := active
    have h : paths = {b} := by
      ext x
      simp only [paths, mem_image, mem_singleton]
      exact ⟨fun ⟨j, hj, hx⟩ => hx ▸ uniform j hj, fun hx => ⟨i, hi, (uniform i hi).trans hx.symm⟩⟩
    simp [h]
  · intro hf ht
    have h : paths = univ := eq_univ_of_forall fun b => by cases b <;> assumption
    simp [h]

/-- Closing the slow set under shared-key ownership allocates all three lanes of each
touched group and covers every slow head. -/
def promoted {G : ℕ} (s : Finset (Fin G × Fin 3)) : Finset (Fin G × Fin 3) :=
  (s.image Prod.fst) ×ˢ univ

/-- Exact group-aligned allocation and exact tax in value-head units. -/
theorem promotion_accounting {G : ℕ} (s : Finset (Fin G × Fin 3)) :
    s ⊆ promoted s ∧ (promoted s).card = 3 * (s.image Prod.fst).card ∧
    ((promoted s) \ s).card = 3 * (s.image Prod.fst).card - s.card := by
  have sub : s ⊆ promoted s := fun h hh => mem_product.mpr ⟨mem_image_of_mem _ hh, mem_univ _⟩
  have size : (promoted s).card = 3 * (s.image Prod.fst).card := by simp [promoted, Nat.mul_comm 3]
  exact ⟨sub, size, by rw [card_sdiff_of_subset sub, size]⟩

/-- Each touched triple has at most two extra heads. Total promotion is bounded by both
the physical head count and three times the slow count. -/
theorem promotion_bounds {G : ℕ} (s : Finset (Fin G × Fin 3)) :
    (promoted s).card ≤ min (3 * G) (3 * s.card) ∧
    ((promoted s) \ s).card ≤ 2 * (s.image Prod.fst).card ∧
    ((promoted s) \ s).card ≤ 2 * s.card ∧
    ∀ k ∈ s.image Prod.fst, (univ.filter (fun i : Fin 3 => (k, i) ∉ s)).card ≤ 2 := by
  obtain ⟨_, size, tax⟩ := promotion_accounting s
  have hg : (s.image Prod.fst).card ≤ G := by simpa using (s.image Prod.fst).card_le_univ
  have hs : (s.image Prod.fst).card ≤ s.card := card_image_le
  rw [size, tax, le_min_iff]
  refine ⟨by omega, by omega, by omega, ?_⟩
  intro k hk
  obtain ⟨⟨owner, i⟩, hi, rfl⟩ := mem_image.mp hk
  have sub : (univ.filter (fun j : Fin 3 => (owner, j) ∉ s)) ⊆ univ.erase i := by
    intro j hj
    exact mem_erase.mpr ⟨fun h => (mem_filter.mp hj).2 (h ▸ hi), mem_univ _⟩
  simpa using card_le_card sub

/-- Taking lane zero in every group attains the full two-extra-heads-per-slow-head tax. -/
theorem one_slow_per_triple (G : ℕ) :
    let s := (univ : Finset (Fin G)) ×ˢ ({0} : Finset (Fin 3))
    s.card = G ∧ (promoted s).card = 3 * G ∧ ((promoted s) \ s).card = 2 * G := by
  intro s
  have img : s.image Prod.fst = univ := eq_univ_of_forall fun k =>
    mem_image.mpr ⟨(k, 0), by simp [s], rfl⟩
  obtain ⟨_, size, tax⟩ := promotion_accounting s
  have count : s.card = G := by simp [s]
  rw [size, tax, img, count, card_univ, Fintype.card_fin]
  omega

end Heads

section Seeding

variable {D E : ℕ}

/-- Dispatch probability resident on the device. -/
def hit (q : Fin E → ℝ) (s : Finset (Fin E)) : ℝ := ∑ i ∈ s, q i

/-- Offline pooled expert weights with one weight per calibration domain. -/
def pooled (w : Fin D → ℝ) (q : Fin D → Fin E → ℝ) (i : Fin E) : ℝ := ∑ d, w d * q d i

/-- Mixing domains commutes exactly with computing resident dispatch mass. -/
theorem pooled_hit (w : Fin D → ℝ) (q : Fin D → Fin E → ℝ) (s : Finset (Fin E)) :
    hit (pooled w q) s = ∑ d, w d * hit (q d) s := by
  simp only [hit, pooled, mul_sum]
  exact sum_comm

/-- The no-improving-exchange condition on the pooled rows characterizes all maximizers
of the weighted objective, including arbitrary choices among boundary ties. -/
theorem mixture_exchange (w : Fin D → ℝ) (q : Fin D → Fin E → ℝ) (c : ℕ)
    (s : Finset (Fin E)) :
    isTopK (pooled w q) c s ↔ s.card = c ∧ ∀ t : Finset (Fin E), t.card = c →
      ∑ d, w d * hit (q d) t ≤ ∑ d, w d * hit (q d) s := by
  simp_rw [← pooled_hit]
  exact QFNMoEHotSetCachingAndBookendSchedule.top_residency ..

/-- Every feasible slot budget has a top-mass resident set. -/
theorem top_seed_exists (q : Fin E → ℝ) {c : ℕ} (hc : c ≤ E) :
    ∃ s, isTopK q c s := by
  classical
  obtain ⟨s, hs, opt⟩ := (univ.powersetCard c).exists_max_image (hit q)
    (powersetCard_nonempty.mpr (by simpa using hc))
  refine ⟨s, (QFNMoEHotSetCachingAndBookendSchedule.top_residency ..).2
    ⟨(mem_powersetCard.mp hs).2, fun t ht => opt _ (mem_powersetCard.mpr ⟨subset_univ _, ht⟩)⟩⟩

/-- A source seed disjoint from the entire target support captures zero target dispatches. -/
theorem disjoint_domain_zero (q : Fin E → ℝ) (source target : Finset (Fin E))
    (hd : Disjoint source target) (support : ∀ i ∉ target, q i = 0) :
    hit q source = 0 := sum_eq_zero fun i hi => support i (disjoint_left.mp hd hi)

/-- Split any capacity-Dk comparator into D equal pieces. Every piece is dominated by
a top-k choice, giving the exact proportional bound without distributional assumptions. -/
theorem quota_mass (q : Fin E → ℝ) {k : ℕ} {s t : Finset (Fin E)}
    (hs : isTopK q k s) (ht : t.card = D * k) : hit q t ≤ D * hit q s := by
  classical
  let e : Fin D × Fin k ≃ ↥t := Fintype.equivOfCardEq (by simp [ht])
  let row (d : Fin D) : Fin k ↪ Fin E :=
    ⟨fun i => (e (d, i)).val, fun i j h => (Prod.mk.inj (e.injective (Subtype.ext h))).2⟩
  have bound (d : Fin D) : (∑ i, q (row d i)) ≤ hit q s := by
    rw [← sum_map]
    apply ((QFNMoEHotSetCachingAndBookendSchedule.top_residency ..).1 hs).2
    simp
  calc
    hit q t = ∑ j, q (e j).val := (sum_coe_sort t q).symm.trans (e.sum_comp _).symm
    _ = ∑ d, ∑ i, q (row d i) := Fintype.sum_prod_type _
    _ ≤ ∑ _ : Fin D, hit q s := sum_le_sum fun d _ => bound d
    _ = _ := by simp

/-- A union of domain top-k seeds fits capacity Dk and delivers at least 1/D of each
domain's own capacity-Dk optimum. A positive optimum therefore gives a positive floor. -/
theorem balanced_domain_floor {k : ℕ} (hD : 0 < D) (hk : k ≤ E)
    (q : Fin D → Fin E → ℝ) (hq : ∀ d i, 0 ≤ q d i) :
    ∃ mix : Finset (Fin E), mix.card ≤ D * k ∧ ∀ d (t : Finset (Fin E)), t.card = D * k →
      hit (q d) t / D ≤ hit (q d) mix := by
  classical
  choose seeds top using fun d => top_seed_exists (q d) hk
  refine ⟨univ.biUnion seeds, card_biUnion_le.trans ?_, ?_⟩
  · simp [(fun d => (top d).1)]
  · intro d t ht
    have sub : seeds d ⊆ univ.biUnion seeds := fun _ hi => mem_biUnion.mpr ⟨d, mem_univ _, hi⟩
    have le : hit (q d) (seeds d) ≤ hit (q d) (univ.biUnion seeds) :=
      sum_le_sum_of_subset_of_nonneg sub fun i _ _ => hq d i
    apply (div_le_iff₀ (by exact_mod_cast hD : (0 : ℝ) < D)).2
    simpa [mul_comm] using (quota_mass _ (top d) ht).trans
      (mul_le_mul_of_nonneg_left le (Nat.cast_nonneg D))

/-- Sharp minimax upper witness. Under uniform mass on each separate C-expert domain,
some domain gets at most k/C = 1/D when C = Dk, for every possible startup cache. -/
theorem uniform_disjoint_ceiling {c k : ℕ} (hD : 0 < D) (hc : 0 < c) (slots : Finset (Fin D × Fin c))
    (budget : slots.card ≤ D * k) :
    ∃ d : Fin D, (((slots.filter (fun i => i.1 = d)).card : ℝ) / c) ≤ (k : ℝ) / c := by
  have total := card_eq_sum_card_fiberwise (s := slots) (t := univ)
    (f := Prod.fst) (fun _ _ => mem_univ _)
  have avg : (∑ d : Fin D, (slots.filter (fun i => i.1 = d)).card) ≤ ∑ _ : Fin D, k := by
    simpa [← total] using budget
  let : Nonempty (Fin D) := ⟨⟨0, hD⟩⟩
  obtain ⟨d, _, small⟩ := exists_le_of_sum_le univ_nonempty avg
  exact ⟨d, (div_le_div_iff_of_pos_right (by exact_mod_cast hc : (0 : ℝ) < c)).2
    (by exact_mod_cast small)⟩

end Seeding

section Router

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- A bounded activation gives a sharp weight-only upper envelope for one logit. -/
theorem row_envelope (w x : V) {R : ℝ} (hx : ‖x‖ ≤ R) : |⟪w, x⟫| ≤ ‖w‖ * R :=
  (abs_real_inner_le_norm ..).trans (mul_le_mul_of_nonneg_left hx (norm_nonneg w))

/-- Cauchy–Schwarz applied to the row difference controls both signs of the logit gap. -/
theorem logit_gap (u v x : V) : |⟪u, x⟫ - ⟪v, x⟫| ≤ ‖u - v‖ * ‖x‖ := by
  rw [← inner_sub_left]
  exact abs_real_inner_le_norm ..

/-- The exact squared distance separates norm mismatch from angular mismatch. -/
theorem cosine_gap_identity (u v : V) {c : ℝ} (h : ⟪u, v⟫ = c * (‖u‖ * ‖v‖)) :
    ‖u - v‖ ^ 2 = (‖u‖ - ‖v‖) ^ 2 + 2 * ‖u‖ * ‖v‖ * (1 - c) := by
  rw [norm_sub_sq_real, h]
  ring

/-- Close cosine and similar lengths certify close logits on every input in the unit ball. -/
theorem unit_ball_cosine_certificate (u v x : V) {ε : ℝ} (hu : 0 < ‖u‖) (hv : 0 < ‖v‖)
    (hx : ‖x‖ ≤ 1) (hc : 1 - ε ≤ ⟪u, v⟫ / (‖u‖ * ‖v‖)) :
    |⟪u, x⟫ - ⟪v, x⟫| ≤ Real.sqrt ((‖u‖ - ‖v‖)^2 + 2 * ‖u‖ * ‖v‖ * ε) := by
  have h := (le_div_iff₀ (mul_pos hu hv)).1 hc
  have sq : ‖u - v‖^2 ≤ (‖u‖ - ‖v‖)^2 + 2 * ‖u‖ * ‖v‖ * ε := by
    rw [norm_sub_sq_real]
    linarith
  have cap := mul_le_mul_of_nonneg_left hx (norm_nonneg (u - v))
  exact (logit_gap u v x).trans ((by simpa using cap : ‖u - v‖ * ‖x‖ ≤ ‖u - v‖).trans
    (by simpa using Real.sqrt_le_sqrt sq))

/-- An observed positive alignment with a large row certifies strict dominance once its
lower logit exceeds the competing row's entire norm envelope. -/
theorem directional_dominance (u v x : V) {a : ℝ} (hx : 0 < ‖x‖)
    (alignment : (a * ‖u‖) * ‖x‖ ≤ ⟪u, x⟫) (margin : ‖v‖ < a * ‖u‖) :
    ⟪v, x⟫ < ⟪u, x⟫ :=
  ((le_abs_self _).trans (abs_real_inner_le_norm v x)).trans_lt
    ((mul_lt_mul_of_pos_right margin hx).trans_le alignment)

/-- Rows of lengths 5.5 and 1 on perpendicular axes. The first logit vanishes on the
entire live line and the second equals the signed activation along that line. -/
theorem dead_high_norm_router :
    let row (i : Fin 2) (a : ℝ) := EuclideanSpace.single i a
    ‖row 0 (11/2)‖ = (11/2 : ℝ) ∧ ‖row 1 1‖ = 1 ∧
    ∀ t : ℝ, ⟪row 0 (11/2), row 1 t⟫ = 0 ∧ ⟪row 1 1, row 1 t⟫ = t := by
  intro row
  norm_num [row, PiLp.norm_single, Real.norm_eq_abs, EuclideanSpace.inner_single_left,
    PiLp.single_apply]

/-- Over any positive live trace the larger row wins zero times and its competitor wins every
dispatch, with strict comparisons on every token. -/
theorem dead_dispatch_count {n : ℕ} (trace : Fin n → ℝ) (live : ∀ i, 0 < trace i) :
    let z (a : Fin 2) (w : ℝ) (i : Fin n) :=
      ⟪EuclideanSpace.single a w, EuclideanSpace.single (1 : Fin 2) (trace i)⟫
    (univ.filter (fun i => z 1 1 i ≤ z 0 (11/2) i)).card = 0 ∧
    (univ.filter (fun i => z 0 (11/2) i < z 1 1 i)).card = n := by
  intro z
  have logits := dead_high_norm_router.2.2
  simp only [z, (fun i => (logits (trace i)).1), (fun i => (logits (trace i)).2)]
  simp [live, fun i => (live i).not_ge]

end Router

section TensorParallel

/-- Quotient/remainder allocation of N indivisible blocks, with the lighter ranks first. -/
def blockLayout (N P : ℕ) : List ℕ :=
  List.replicate (P - N % P) (N / P) ++ List.replicate (N % P) (N / P + 1)

/-- The width of the slowest rank in an optimal physical block layout. -/
def maxWidth (F P b : ℕ) : ℕ := b * ((F ⌈/⌉ b) ⌈/⌉ P)

/-- A per-rank physical column cap must cover every padded source block across P ranks. -/
theorem partition_lower_bound {F P b m : ℕ} (hP : 0 < P) (hb : 0 < b)
    (blocks : List ℕ) (ranks : blocks.length = P) (cover : F ⌈/⌉ b ≤ blocks.sum)
    (cap : ∀ n ∈ blocks, b * n ≤ m) : maxWidth F P b ≤ m := by
  have h := blocks.sum_le_length_nsmul (m / b) fun n hn =>
    (Nat.le_div_iff_mul_le hb).2 (by simpa [Nat.mul_comm] using cap n hn)
  rw [ranks, nsmul_eq_mul] at h
  rw [maxWidth, Nat.mul_comm b, ← Nat.le_div_iff_mul_le hb]
  exact (ceilDiv_le_iff_le_mul hP).2 (cover.trans h)

/-- Balancing conserves both the number of ranks and the total number of blocks. -/
theorem balanced_conservation (N P : ℕ) (hP : 0 < P) :
    (blockLayout N P).length = P ∧ (blockLayout N P).sum = N := by
  have rem := (Nat.mod_lt N hP).le
  have balance := congrArg (· * (N / P)) (Nat.sub_add_cancel rem)
  simp only [Nat.add_mul] at balance
  simp only [blockLayout, List.length_append, List.length_replicate, Nat.sub_add_cancel rem,
    List.sum_append, List.sum_replicate, nsmul_eq_mul, Nat.mul_add, Nat.mul_one, true_and]
  simp only [Nat.cast_id]
  rw [← Nat.add_assoc, balance, Nat.div_add_mod]

/-- Every constructed rank holds at most the ceiling of mean block count. -/
theorem balanced_rank_cap (N P : ℕ) (hP : 0 < P) (n : ℕ) (hn : n ∈ blockLayout N P) :
    n ≤ N ⌈/⌉ P := by
  have covers : N ≤ P * (N ⌈/⌉ P) := (ceilDiv_le_iff_le_mul hP).1 le_rfl
  have splitN := Nat.div_add_mod N P
  simp only [blockLayout, List.mem_append, List.mem_replicate] at hn
  rcases hn with ⟨_, rfl⟩ | ⟨hr, rfl⟩
  · exact Nat.le_of_mul_le_mul_left (by omega : P * (N / P) ≤ P * (N ⌈/⌉ P)) hP
  · exact Nat.lt_of_mul_lt_mul_left (by omega : P * (N / P) < P * (N ⌈/⌉ P))

/-- A makespan budget is feasible exactly at or above the nested ceiling formula.
The witnesses store exactly the minimum number of whole blocks covering F columns. -/
theorem minimum_makespan {F P b m : ℕ} (hP : 0 < P) (hb : 0 < b) :
    (∃ blocks : List ℕ, blocks.length = P ∧ blocks.sum = F ⌈/⌉ b ∧
      ∀ n ∈ blocks, b * n ≤ m) ↔ maxWidth F P b ≤ m := by
  constructor
  · rintro ⟨blocks, ranks, cover, cap⟩
    exact partition_lower_bound hP hb blocks ranks cover.ge cap
  · intro hm
    obtain ⟨ranks, cover⟩ := balanced_conservation (F ⌈/⌉ b) P hP
    exact ⟨_, ranks, cover, fun n hn =>
      (Nat.mul_le_mul_left b (balanced_rank_cap _ _ hP n hn)).trans hm⟩

/-- If bP divides F, every rank receives the same physical width with zero padding. -/
theorem divisible_uniform {F P b : ℕ} (hP : 0 < P) (hb : 0 < b) (align : b * P ∣ F) :
    ∃ k : ℕ, F = P * (b * k) ∧ blockLayout (F ⌈/⌉ b) P = List.replicate P k ∧
      maxWidth F P b = b * k := by
  obtain ⟨k, rfl⟩ := align
  have hbdiv : (b * P * k) ⌈/⌉ b = P * k := by
    rw [Nat.mul_assoc]
    exact smul_ceilDiv hb _
  have hpdiv : (P * k) ⌈/⌉ P = k := smul_ceilDiv hP _
  refine ⟨k, by ac_rfl, ?_, by rw [maxWidth, hbdiv, hpdiv]⟩
  simp [blockLayout, hbdiv, Nat.ne_of_gt hP]

/-- Raw Q2_0 has ten blocks, two light ranks, two heavy ranks and a 64-column skew. -/
theorem raw_qfn_partition :
    (640 : ℕ) ⌈/⌉ 64 = 10 ∧ (10 : ℕ) ⌈/⌉ 4 = 3 ∧
    ((blockLayout 10 4).map (64 * ·)) = [128, 128, 192, 192] ∧
    maxWidth 640 4 64 = 192 ∧ (192 - 128 : ℕ) = 64 ∧ (192 / 160 : ℚ) = 6/5 := by
  norm_num [blockLayout, maxWidth, Nat.ceilDiv_eq_add_pred_div]

/-- Repacking to K32 gives five blocks per rank and a 5/6 width ratio. For any common
per-column byte cost the width-dependent allocation skew vanishes. -/
theorem symmetric_qfn_partition (bytes : ℕ) :
    32 * 4 ∣ (640 : ℕ) ∧ ((blockLayout (640 ⌈/⌉ 32) 4).map (32 * ·)) = [160, 160, 160, 160] ∧
    maxWidth 640 4 32 = 160 ∧ 160 * bytes - 160 * bytes = 0 ∧
    (maxWidth 640 4 32 : ℚ) / (maxWidth 640 4 64 : ℚ) = 5/6 := by
  norm_num [blockLayout, maxWidth, Nat.ceilDiv_eq_add_pred_div]

end TensorParallel

end MLResearch.QFNStartupGDNLayoutAndRouterSeeding
