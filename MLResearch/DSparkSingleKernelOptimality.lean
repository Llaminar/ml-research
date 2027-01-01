/-
Copyright (c) 2027 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.MTPContinuousBatchingOptimality

/-!
# Batch 34, Track 113. A single-launch DSpark block drafter

Logical rows are vertices of a fixed evaluation graph. A compulsory byte
is a cold, independently required byte of a fixed representation. Clocks
price causal edges, independently of the mechanism used to publish them.
None of these models predicts a compiler allocation or a cache hit.
-/

namespace MLResearch.DSparkSingleKernelOptimality

open Finset MTPContinuousBatchingOptimality

variable {P B k last E : ℕ}

/-- The full block stride survives compaction. -/
abbrev Row (P B : ℕ) := Fin P × Fin B

/-- Rows in the prefix of every seat. -/
def live (P : ℕ) (h : k ≤ B) : Finset (Row P B) :=
  univ ×ˢ (univ.image (Fin.castLE h))

theorem live_card (P : ℕ) (h : k ≤ B) : #(live P h) = P * k := by
  simp [live, card_image_of_injective _ (Fin.castLE_injective h)]

/-- Dependency closure. Layer indices run from zero through last, inclusive.
KV includes all its row-local prerequisites. Body includes Q, attention
output, projections, router and both FFNs. -/
structure Closed (last : ℕ) (h : k ≤ B) (kv body : ℕ → Finset (Row P B)) : Prop where
  need : live P h ⊆ body last
  attend : ∀ l ≤ last, ∀ r ∈ body l, ∀ j, (r.1, j) ∈ kv l
  prior : ∀ l < last, kv (l + 1) ⊆ body l

theorem all_kv {h : k ≤ B} {kv body : ℕ → Finset (Row P B)}
    (c : Closed last h kv body) (pos : 0 < k) (l : ℕ) (hl : l ≤ last) :
    kv l = univ := by
  induction hl using Nat.decreasingInduction with
  | self =>
    apply eq_univ_of_forall
    intro r
    let i : Fin k := ⟨0, pos⟩
    have mem : (r.1, i.castLE h) ∈ live P h :=
      mem_product.mpr ⟨mem_univ _, mem_image_of_mem _ (mem_univ i)⟩
    exact c.attend last le_rfl _ (c.need mem) r.2
  | of_succ l hl ih =>
    apply eq_univ_of_forall
    intro r
    exact c.attend l hl.le r (c.prior l hl (by rw [ih]; exact mem_univ _)) r.2

/-- Tight minima for every layer, including a matching feasible schedule. -/
theorem tight_rows (h : k ≤ B) (pos : 0 < k) (last P : ℕ) :
    let trim := fun l => if l = last then live P h else univ
    Closed last h (fun _ => univ) trim ∧
    ∀ kv body : ℕ → Finset (Row P B), Closed last h kv body →
      (∀ l ≤ last, #(kv l) = P * B) ∧ (∀ l < last, body l = univ) ∧
      P * k ≤ #(body last) := by
  intro trim
  refine ⟨⟨by simp [trim], fun _ _ _ _ _ => mem_univ _, ?_⟩, ?_⟩
  · intro l hl
    simp [trim, hl.ne]
  · intro kv body c
    refine ⟨fun l hl => by simp [all_kv c pos l hl, Row], ?_, ?_⟩
    · intro l hl
      exact univ_subset_iff.mp ((all_kv c pos (l + 1) hl) ▸ c.prior l hl)
    · rw [← live_card P h]
      exact card_le_card c.need

/-- Even an exact Boolean OR of a seat's key bits cannot in general
be computed from a strict subset. A witness to worst-case necessity,
independent of the dependency-closure accounting. -/
theorem missing_key (read : Finset (Fin B)) (j : Fin B) (skip : j ∉ read) :
    ∃ x y : Fin B → Bool, (∀ i ∈ read, x i = y i) ∧
      (∃ i, x i = true) ∧ ¬ ∃ i, y i = true := by
  refine ⟨fun i => decide (i = j), fun _ => false, ?_, ⟨j, by simp⟩, by simp⟩
  intro i hi
  have ne : i ≠ j := fun eq => skip (eq ▸ hi)
  simp [ne]

theorem work_saving (P k B w : ℕ) (hp : 0 < P) (hw : 0 < w) (hk : k < B) :
    P * k * w < P * B * w ∧ P * k * w + P * (B - k) * w = P * B * w := by
  refine ⟨Nat.mul_lt_mul_of_pos_right (Nat.mul_lt_mul_of_pos_left hk hp) hw, ?_⟩
  rw [← Nat.add_mul, ← Nat.mul_add, Nat.add_sub_of_le hk.le]

theorem two_of_five (P w : ℕ) : 5 * (P * 2 * w) = 2 * (P * 5 * w) := by ring

section Evaluation

variable {X V Y T : Type}

/-- All block keys are visible. Ring, seat, absolute positions, weights and
rounding rules can be captured by the functions. T may contain the entire
proposal and confidence history. -/
def terminal (x : Fin B → X) (kv : Fin B → X → V)
    (body : Fin B → X → (Fin B → V) → Y) (i : Fin B) :=
  body i (x i) (fun j => kv j (x j))

/-- A sequential predecessor fold. The guard prevents any out-of-range read. -/
def recurrence {n : ℕ} (next : T → Y → T) (anchor : T) (a : Fin n → Y) : ℕ → T
  | 0 => anchor
  | t + 1 => if h : t < n then next (recurrence next anchor a t) (a ⟨t, h⟩) else anchor

/-- Arbitrary word-level operations, including nonassociative reductions.
No assumption of equality between different arithmetic policies. -/
theorem prefix_exact (h : k ≤ B) (a : Fin B → Y) (b : Fin k → Y)
    (same : ∀ i, b i = a (i.castLE h)) (next : T → Y → T) (anchor : T)
    (t : ℕ) (ht : t ≤ k) :
    recurrence next anchor b t = recurrence next anchor a t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    have small : t < k := ht
    rw [recurrence, recurrence, dite_eq_left small, dite_eq_left (small.trans_le h),
      ih small.le, same]
    rfl

/-- The compact implementation constructs only k query/body calls. -/
theorem trimmed_recurrence (h : k ≤ B) (x : Fin B → X) (kv : Fin B → X → V)
    (body : Fin B → X → (Fin B → V) → Y) (next : T → Y → T) (anchor : T) :
    recurrence next anchor
      (fun i : Fin k => body (i.castLE h) (x (i.castLE h)) (fun j => kv j (x j))) k =
    recurrence next anchor (terminal x kv body) k :=
  prefix_exact h (terminal x kv body) _ (fun _ => rfl) next anchor k le_rfl

end Evaluation

section Routes

variable {R : Type} {s t : Finset R} (route : R → Finset (Fin E))

theorem union_bounds (s : Finset R) (K : ℕ) (size : ∀ r ∈ s, #(route r) = K)
    (hs : s.Nonempty) :
    K ≤ #(s.biUnion route) ∧ #(s.biUnion route) ≤ min E (#s * K) := by
  obtain ⟨r, hr⟩ := hs
  refine ⟨(size r hr) ▸ card_le_card (subset_biUnion_of_mem route hr), le_min ?_ ?_⟩
  · simpa using card_le_univ (s.biUnion route)
  · exact card_biUnion_le.trans (by rw [sum_congr rfl size]; simp)

theorem union_saving (h : s ⊆ t) :
    #(s.biUnion route) ≤ #(t.biUnion route) ∧
    (#(s.biUnion route) < #(t.biUnion route) ↔ ∃ e ∈ t.biUnion route, e ∉ s.biUnion route) := by
  have sub : s.biUnion route ⊆ t.biUnion route := by
    intro e he
    obtain ⟨r, hr, he⟩ := mem_biUnion.mp he
    exact mem_biUnion.mpr ⟨r, h hr, he⟩
  refine ⟨card_le_card sub, ?_⟩
  rw [← ssubset_iff_of_subset sub]
  exact ⟨fun lt => ⟨sub, fun back => lt.not_ge (card_le_card back)⟩, card_lt_card⟩

theorem repeated_routes (s : Finset R) (hs : s.Nonempty) (a : Finset (Fin E)) :
    s.biUnion (fun _ => a) = a := by
  ext e
  simp [show ∃ x, x ∈ s from hs]

/-- Count distinct experts by indicators on a finite sample space. For
independent uniform K-subsets the per-expert miss fraction is (1-K/E)^n.
Within-row independence of the K draws is neither needed nor generally true. -/
theorem mean_union {Ω : Type} [Fintype Ω] [Nonempty Ω]
    (seen : Ω → Finset (Fin E)) (n K : ℕ)
    (miss : ∀ e, (#{w | e ∉ seen w} : ℝ) =
      Fintype.card Ω * (1 - (K : ℝ) / E) ^ n) :
    (∑ w, (#(seen w) : ℝ)) / Fintype.card Ω = E * (1 - (1 - (K : ℝ) / E) ^ n) := by
  have count (w : Ω) :
      (#(seen w) : ℝ) = E - ∑ e : Fin E, if e ∉ seen w then (1 : ℝ) else 0 := by
    rw [sum_boole, show (univ.filter fun e => e ∉ seen w) = (seen w)ᶜ by ext; simp, card_compl]
    rw [Nat.cast_sub (card_le_univ _), Fintype.card_fin]
    ring
  simp_rw [count]
  rw [sum_sub_distrib, sum_comm (s := univ) (t := univ) (f := fun w e =>
    if e ∉ seen w then (1 : ℝ) else 0)]
  simp_rw [sum_boole, miss]
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [div_eq_iff (by positivity)]
  ring

theorem mean_strict {m n : ℕ} (h : m < n) :
    256 * (1 - (250 / 256 : ℝ) ^ m) < 256 * (1 - (250 / 256 : ℝ) ^ n) := by
  have a : (0 : ℝ) < 250 / 256 := by norm_num
  have b := pow_lt_one₀ a.le (show (250 / 256 : ℝ) < 1 by norm_num)
    (Nat.sub_pos_of_lt h).ne'
  have less := mul_lt_mul_of_pos_left b (pow_pos a m)
  rw [← pow_add, Nat.add_sub_of_le h.le, mul_one] at less
  linarith

end Routes

/-- Independent rows are functions from row indices to equiprobable
outcomes. Only the one-row marginal needs to be supplied. -/
theorem independent_union {Ω : Type} [Fintype Ω] [Nonempty Ω]
    (one : Ω → Finset (Fin E)) (n K : ℕ)
    (balanced : ∀ e, (#{w | e ∉ one w} : ℝ) =
      Fintype.card Ω * (1 - (K : ℝ) / E)) :
    (∑ f : Fin n → Ω, (#(univ.biUnion fun i => one (f i)) : ℝ)) /
      Fintype.card (Fin n → Ω) = E * (1 - (1 - (K : ℝ) / E) ^ n) := by
  apply mean_union (fun f : Fin n → Ω => univ.biUnion fun i => one (f i))
  intro e
  have eq : (univ.filter fun f : Fin n → Ω => e ∉ univ.biUnion fun i => one (f i)) =
      Fintype.piFinset (fun _ : Fin n => univ.filter fun w => e ∉ one w) := by
    ext f
    simp [Fintype.mem_piFinset]
  rw [eq, Fintype.card_piFinset_const, Nat.cast_pow, balanced, mul_pow,
    Fintype.card_fun, Fintype.card_fin, Nat.cast_pow]

section Traffic

/-- Independent cold byte ranges. The extra term covers all other
transfers, including activation writebacks and cache reloads. -/
def traffic {ι : Type} (needed : Finset ι) (size reads : ι → ℕ) (extra : ℕ) :=
  (∑ i ∈ needed, size i * reads i) + extra

theorem compulsory {ι : Type} (needed : Finset ι) (size reads : ι → ℕ) (extra : ℕ)
    (cover : ∀ i ∈ needed, 1 ≤ reads i) :
    let floor := ∑ i ∈ needed, size i
    floor + extra ≤ traffic needed size reads extra ∧
    traffic needed size (fun _ => 1) 0 = floor ∧
    ((∃ i ∈ needed, 0 < size i ∧ 1 < reads i) → floor < traffic needed size reads extra) := by
  have lower (i) (hi : i ∈ needed) : size i ≤ size i * reads i :=
    Nat.le_mul_of_pos_right _ (cover i hi)
  refine ⟨Nat.add_le_add_right (sum_le_sum lower) _, by simp [traffic], ?_⟩
  rintro ⟨i, hi, pos, twice⟩
  exact lt_of_lt_of_le (sum_lt_sum lower ⟨i, hi, by
    simpa using Nat.mul_lt_mul_of_pos_left twice pos⟩) (Nat.le_add_right _ _)

/-- Exact union across *layer-tagged* experts. Reuse never crosses layers. -/
def expertCount (h : k ≤ B) (routes : ℕ → Row P B → Finset (Fin E)) :=
  #(univ.biUnion (routes 0)) + #(univ.biUnion (routes 1)) + #((live P h).biUnion (routes 2))

theorem undeduplicated (h : k ≤ B) (routes : ℕ → Row P B → Finset (Fin E))
    (size : ∀ l r, #(routes l r) = 6) :
    expertCount h routes ≤ (2 * (P * B) + P * k) * 6 := by
  have bound (l : ℕ) (s : Finset (Row P B)) : #(s.biUnion (routes l)) ≤ #s * 6 :=
    card_biUnion_le.trans (by simp [size])
  have full (l) : #(univ.biUnion (routes l)) ≤ P * B * 6 := by
    simpa [Row] using bound l univ
  have tail := bound 2 (live P h)
  rw [live_card] at tail
  unfold expertCount
  nlinarith [full 0, full 1]

/-- Bytes for a complete set of INT8 column groups with one FP16 scale per K32. -/
def plane (v width : ℕ) := v * (width + width / 32 * 2)

theorem plane_sizes :
    plane 129280 4096 = 562626560 ∧ plane 129280 256 = 35164160 ∧
    plane 64640 4096 = 281313280 ∧ plane 64640 256 = 17582080 ∧
    3 * 4096 * 2048 / 32 * 17 = 13369344 := by decide

/-- Dense, ingress, exit, ring and mandatory endpoint bytes are in fixed.
U is the sum of the three union sizes. W2 is initially cold. -/
def cold (fixed U expert v : ℕ) :=
  fixed + U * expert + plane v 4096 + plane v 256

theorem extra_passes (fixed U expert v dup passes : ℕ)
    (he : 0 < expert) (hv : 0 < v) :
    cold fixed U expert v <
      fixed + (U + dup) * expert + (1 + passes) * plane v 4096 + plane v 256 ↔
    0 < dup ∨ 0 < passes := by
  have hh : 0 < plane v 4096 := Nat.mul_pos hv (by decide)
  unfold cold
  rw [Nat.add_mul, Nat.add_mul, one_mul]
  constructor
  · intro h
    by_contra! z
    simp [Nat.eq_zero_of_le_zero z.1, Nat.eq_zero_of_le_zero z.2] at h
  · rintro (hd | hp)
    · have := Nat.mul_pos hd he
      omega
    · have := Nat.mul_pos hp hh
      omega

theorem bf16_head (v : ℕ) (hv : 0 < v) :
    plane v 4096 < v * 4096 * 2 := by
  unfold plane
  omega

/-- Even if every later W2 pass misses, at most 4/17 extra compulsory
bytes for k ≤ 5, plus explicitly priced scratch and any other excess. -/
theorem reload_bound (fixed U expert v misses extra : ℕ) (hm : misses ≤ 4) :
    let base := cold fixed U expert v
    17 * (base + misses * plane v 256 + extra) ≤ 21 * base + 17 * extra := by
  have le := Nat.mul_le_mul_right (plane v 256) hm
  dsimp [cold, plane] at *
  omega

/-- Packed payloads only. The paired TP Gate/Up plane duplicates two
sets of 256 scale bytes. TP replicates QueryA, KV, HC and router. -/
def denseCells (ranks : ℕ) :=
  4096 * (1024 + 512) + (3 * 4096 * 8192 + 3 * 4096 * 2048) / ranks

/-- F32 mixers, norms, sinks and bias plus the BF16 router on each participant. -/
def smallWeights (ranks : ℕ) :=
  4 * (2 * (16384 * 24 + 24 + 3 + 4096) + 64 / ranks + 1024 + 512 + 256) +
    2 * 4096 * 256

theorem dense_payload :
    denseCells 1 / 32 * 34 + smallWeights 1 = 145661400 ∧
    denseCells 2 + denseCells 2 / 16384 + 512 + smallWeights 2 = 74493912 ∧
    4 * (16384 * 4 + 4 + 1 + 4096) + 4352 * 2 = 287252 := by decide

/-- Three layers, one range per active expert, counted independently.
Head and W2 multiplicities are HBM fills, not instructions. -/
def layerBytes (r : Row P B → Finset (Fin E)) (s : Finset (Row P B))
    (expert : ℕ) (reads : Fin E → ℕ) := traffic (s.biUnion r) (fun _ => expert) reads 0

/-- Cold compulsory ranges with multiplicities, including residual traffic. -/
def streamBytes (h : k ≤ B) (r : ℕ → Row P B → Finset (Fin E))
    (fixed expert v : ℕ) (reads : ℕ → Fin E → ℕ) (head bias extra : ℕ) :=
  fixed + layerBytes (r 0) univ expert (reads 0) + layerBytes (r 1) univ expert (reads 1) +
    layerBytes (r 2) (live P h) expert (reads 2) + head * plane v 4096 +
    bias * plane v 256 + extra

theorem grouped_optimal (h : k ≤ B) (r : ℕ → Row P B → Finset (Fin E))
    (fixed expert v : ℕ) (reads : ℕ → Fin E → ℕ) (head bias extra : ℕ)
    (cover : ∀ l ≤ 2, ∀ e ∈ (if l = 2 then live P h else univ).biUnion (r l),
      1 ≤ reads l e) (hh : 1 ≤ head) (hb : 1 ≤ bias) :
    let floor := cold fixed (expertCount h r) expert v
    floor + extra ≤ streamBytes h r fixed expert v reads head bias extra ∧
    streamBytes h r fixed expert v (fun _ _ => 1) 1 1 0 = floor := by
  have low (l : ℕ) (hl : l ≤ 2) :
      let s := if l = 2 then live P h else univ
      #(s.biUnion (r l)) * expert ≤ layerBytes (r l) s expert (reads l) := by
    intro s
    simpa [layerBytes] using
      (compulsory (s.biUnion (r l)) (fun _ => expert) (reads l) 0 (cover l hl)).1
  have x := low 0 (by decide)
  have y := low 1 (by decide)
  have z := low 2 le_rfl
  norm_num only [Nat.reduceEqDiff, ite_true, ite_false] at x y z
  have u := Nat.le_mul_of_pos_left (plane v 4096) hh
  have w := Nat.le_mul_of_pos_left (plane v 256) hb
  dsimp only [streamBytes, cold, expertCount]
  constructor
  · simp only [Nat.add_mul]
    omega
  · simp only [layerBytes, traffic, mul_one, sum_const, smul_eq_mul, add_zero, one_mul]
    ring

/-- A head job owns 128 consecutive columns. One warp owns a group of
16 and one K slab contains four K32 blocks. Every weight has exactly
one logical owner regardless of the number of live row banks. -/
theorem panel_owner (v c d : ℕ) (hc : c < v) (hd : d < 4096) :
    ∃! tile : ℕ × ℕ × ℕ, tile.1 < (v + 127) / 128 ∧ tile.2.1 < 8 ∧ tile.2.2 < 32 ∧
      16 * (8 * tile.1 + tile.2.1) ≤ c ∧ c < 16 * (8 * tile.1 + tile.2.1 + 1) ∧
      128 * tile.2.2 ≤ d ∧ d < 128 * (tile.2.2 + 1) := by
  refine ⟨(c / 128, c / 16 % 8, d / 128), ?_, ?_⟩
  · dsimp
    omega
  · rintro ⟨block, warp, slab⟩ h
    simp only [Prod.mk.injEq] at h ⊢
    omega

/-- W2 plus the largest FP32 base-logit array already exceed even
50 MiB on one rank. The TP2 half fits in 50 decimal MB. -/
theorem l2_pressure :
    50 * 1024 * 1024 < plane 129280 256 + 40 * 129280 * 4 ∧
    plane 64640 256 + 40 * 64640 * 4 < 50000000 ∧
    plane 129280 256 + 16 * 129280 * 4 < 50000000 := by decide

/-- Full rings, distinct BF16 lookups and four input/output words, as in
the numerical sweep. Supply the actual per-rank dense byte count. -/
def fixedPayload (dense seats depth : ℕ) :=
  3 * dense + 287252 + 3 * seats * 128 * 584 + (seats + 1) * 8192 +
    seats * depth * 512 + 16 * seats + 16 * seats * depth

/-- Expected count of unique layer/expert pairs under balanced independent
routing. Linearity across the three layers needs no inter-layer independence. -/
noncomputable def meanExperts (seats depth : ℕ) : ℝ :=
  let u := fun n : ℕ => 256 * (1 - (250 / 256 : ℝ) ^ n)
  2 * u (5 * seats) + u (depth * seats)

/-- Expected cold transfer time in microseconds at the requested peak. -/
noncomputable def meanHBM (dense ranks seats depth : ℕ) : ℝ :=
  let v := 129280 / ranks
  ((cold (fixedPayload dense seats depth) 0 0 v : ℝ) +
    meanExperts seats depth * ↑(13369344 / ranks : ℕ)) / 3350000

theorem mean_transfer {Ω : Type} [Fintype Ω] [Nonempty Ω]
    (dense ranks seats depth : ℕ) (u : Ω → ℕ)
    (hu : (∑ w, (u w : ℝ)) / Fintype.card Ω = meanExperts seats depth) :
    (∑ w, (cold (fixedPayload dense seats depth) (u w) (13369344 / ranks)
      (129280 / ranks) : ℝ) / 3350000) / Fintype.card Ω = meanHBM dense ranks seats depth := by
  have ne : (Fintype.card Ω : ℝ) ≠ 0 := by positivity
  unfold meanHBM
  rw [← hu, ← sum_div]
  simp only [cold, Nat.cast_add, Nat.cast_mul, sum_add_distrib, sum_const,
    nsmul_eq_mul, card_univ, ← sum_mul, Nat.cast_zero]
  field_simp
  ring

/-- Sub-microsecond enclosures by rational arithmetic. Both ranks use the
same modeled 3.35 TB/s rate. -/
theorem k_two_rooflines :
    584.86 < meanHBM 145661400 1 1 2 ∧ meanHBM 145661400 1 1 2 < 584.87 ∧
    1884.16 < meanHBM 145661400 1 8 2 ∧ meanHBM 145661400 1 8 2 < 1884.17 ∧
    943.89 < meanHBM 74493912 2 8 2 ∧ meanHBM 74493912 2 8 2 < 943.90 := by
  norm_num [meanHBM, cold, fixedPayload, plane, meanExperts]

end Traffic

section Clocks

/-- One seat. Independent copies have the same critical path. Pre is KV
plus the live queries. Attention includes both output projections. -/
inductive Phase where
  | ingress (row : ℕ)
  | pre (layer row : ℕ)
  | attention (layer row : ℕ)
  | post (layer row : ℕ)
  | exitRow (row : ℕ)
  | head (row : ℕ)
  | winner (row : ℕ)

/-- Edge labels count logical TP2 exchanges for replicated HC, sharded
attention/FFN outputs, and sharded vocabulary. -/
inductive Edge (B k : ℕ) : Phase → Phase → ℕ → Prop where
  | start {i} (hi : i < B) : Edge B k (.ingress i) (.pre 0 i) 0
  | block {l i j} (hl : l ≤ 2) (hi : i < B) (hj : j < if l = 2 then k else B) :
    Edge B k (.pre l i) (.attention l j) 0
  | out {l j} (hl : l ≤ 2) (hj : j < if l = 2 then k else B) :
    Edge B k (.attention l j) (.post l j) 1
  | ffn {l j} (hl : l < 2) (hj : j < B) : Edge B k (.post l j) (.pre (l + 1) j) 1
  | finish {j} (hj : j < k) : Edge B k (.post 2 j) (.exitRow j) 1
  | project {j} (hj : j < k) : Edge B k (.exitRow j) (.head j) 0
  | bias {j} (hj : j < k) : Edge B k (.head j) (.winner j) 1
  | previous {j} (hj : j + 1 < k) : Edge B k (.winner j) (.winner (j + 1)) 1

/-- Charge a per edge plus b per exchange. -/
def Follows (B k a b : ℕ) (t : Phase → ℕ) :=
  ∀ {x y p}, Edge B k x y p → t x + a + p * b ≤ t y

/-- Earliest phase labels measured from ingress. -/
def tick (a b : ℕ) : Phase → ℕ
  | .ingress _ => 0
  | .pre l _ => l * (3 * a + 2 * b) + a
  | .attention l _ => l * (3 * a + 2 * b) + 2 * a
  | .post l _ => l * (3 * a + 2 * b) + 3 * a + b
  | .exitRow _ => 10 * a + 6 * b
  | .head _ => 11 * a + 6 * b
  | .winner i => 11 * a + 6 * b + (i + 1) * (a + b)

theorem clock_feasible (B k a b : ℕ) : Follows B k a b (tick a b) := by
  intro x y p e
  cases e <;> simp only [tick] <;> nlinarith

/-- The last winner attains this lower bound. With unit edge prices it
is 11+k cuts. With unit exchange prices alone it is 6+k peer rounds. -/
theorem clock_optimal (a b : ℕ) (hk : 0 < k) (fit : k ≤ B)
    (t : Phase → ℕ) (ok : Follows B k a b t) :
    tick a b (.winner (k - 1)) = (11 + k) * a + (6 + k) * b ∧
    (11 + k) * a + (6 + k) * b ≤ t (.winner (k - 1)) := by
  have hb := hk.trans_le fit
  have post (l : ℕ) (hl : l ≤ 2) :
      t (.pre l 0) + 2 * a + b ≤ t (.post l 0) := by
    have row : 0 < if l = 2 then k else B := by split <;> assumption
    have x := ok (.block hl hb row)
    have y := ok (.out hl row)
    omega
  have head : 11 * a + 6 * b ≤ t (.head 0) := by
    have := ok (.start hb)
    have := post 0 (by decide)
    have := ok (.ffn (l := 0) (by decide) hb)
    have := post 1 (by decide)
    have := ok (.ffn (l := 1) (by decide) hb)
    have := post 2 le_rfl
    have := ok (.finish hk)
    have := ok (.project hk)
    norm_num at *
    omega
  have chain (i : ℕ) (hi : i < k) : tick a b (.winner i) ≤ t (.winner i) := by
    induction i with
    | zero =>
      have := ok (.bias hk)
      simp only [tick]
      omega
    | succ i ih =>
      have := ok (.previous hi)
      have prior := ih (by omega)
      simp only [tick, Nat.succ_mul] at prior ⊢
      omega
  have eq : tick a b (.winner (k - 1)) = (11 + k) * a + (6 + k) * b := by
    rw [tick, Nat.sub_add_cancel hk]
    ring
  exact ⟨eq, eq ▸ chain (k - 1) (by omega)⟩

/-- Partition the cuts of a path into kernel boundaries and in-kernel
arrivals. The first nonempty execution needs a launch as well. -/
theorem launch_tradeoff (k external internal us : ℕ) (cover : 11 + k ≤ external + internal) :
    1 ≤ external + 1 ∧ 12 + k ≤ (external + 1) + internal ∧
    (external + 1) * us = us + external * us := by
  exact ⟨by omega, by omega, by ring⟩

/-- Two independent ready times. Local publication allows the first
consumer to overlap the straggler. Prices include incremental signaling. -/
theorem arrival_gain (early late work signal : ℕ) (order : early ≤ late) :
    max late (early + work) + signal < max early late + work ↔
      signal < min (late - early) work := by omega

/-- Cut-by-cut assignment of launch boundaries, whole-grid barriers
and local notifications. A dedicated invocation starts in kernel zero.
All cuts must be covered but no particular mechanism is required. -/
inductive Delivery where
  | launch
  | barrier
  | arrival
  deriving DecidableEq

/-- Number of consecutive path cuts implemented by this mechanism. -/
def delivered (schedule : Fin (11 + k) → Delivery) (how : Delivery) :=
  #{i | schedule i = how}

theorem delivery_partition (schedule : Fin (11 + k) → Delivery) :
    delivered schedule .launch + 1 + delivered schedule .barrier +
      delivered schedule .arrival = 12 + k := by
  have all (i : Fin (11 + k)) :
      (if schedule i = .launch then 1 else 0) + (if schedule i = .barrier then 1 else 0) +
      (if schedule i = .arrival then 1 else 0) = 1 := by cases schedule i <;> decide
  have total := sum_congr (s₁ := univ) rfl (fun i _ => all i)
  simp only [sum_add_distrib, sum_boole, sum_const, card_univ, Fintype.card_fin,
    smul_eq_mul, mul_one, Nat.cast_id] at total
  unfold delivered
  omega

theorem one_launch (k : ℕ) :
    let s := fun _ : Fin (11 + k) => Delivery.arrival
    delivered s .launch + 1 = 1 ∧ delivered s .barrier = 0 ∧
    delivered s .arrival = 11 + k ∧ 14 - (delivered s .launch + 1) = 13 := by
  simp [delivered]

end Clocks

section Determinism

/-- A finite score mapped to an order-preserving integer key. Collapse
signed zeros before building the key and reject non-finite logits. -/
abbrev Candidate := ℤ ×ₗ OrderDual ℕ

/-- Compare by score first and break exact ties by lowest global identifier. -/
def candidate (key : ℤ) (token : ℕ) : Candidate := toLex (key, OrderDual.toDual token)

theorem lower_id (key : ℤ) {i j : ℕ} (h : i ≤ j) :
    max (candidate key i) (candidate key j) = candidate key i :=
  max_eq_left (Prod.Lex.toLex_le_toLex.mpr (Or.inr ⟨rfl, h⟩))

theorem winner_permutation {xs ys : List Candidate} (h : xs.Perm ys) (z : Candidate) :
    xs.foldl max z = ys.foldl max z := by
  induction h generalizing z with
  | nil => rfl
  | cons _ _ ih => exact ih _
  | swap i j l =>
    simp only [List.foldl_cons]
    rw [max_assoc, max_assoc, max_comm i j]
  | trans _ _ ih₁ ih₂ => exact (ih₁ z).trans (ih₂ z)

variable {X Y T : Type}

/-- One deterministic fold per seat. Index by reduction position, never
arrival order. The operator can itself depend on the seat's state. -/
theorem ordered_fold (op : X → Y → X) (z : Fin P → X) (part : Fin P → ℕ → Y)
    (order : List ℕ) (s : Fin P) :
    order.foldl (fun acc j i => op (acc i) (part i j)) z s =
      (order.map (part s)).foldl op (z s) := by
  induction order generalizing z with
  | nil => rfl
  | cons j js ih =>
    simp only [List.foldl_cons, List.map_cons]
    exact ih _

/-- Batch projection commutes with the complete sequential feedback loop.
The same input contract may be established by ordered_fold and prefix_exact. -/
theorem batch_invariant (next : T → Y → T) (anchor : Fin P → T)
    (logits : Fin k → Fin P → Y) (s : Fin P) (t : ℕ) :
    recurrence (fun acc row i => next (acc i) (row i)) anchor logits t s =
      recurrence next (anchor s) (fun i => logits i s) t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    by_cases ht : t < k
    · simp [recurrence, ht, ih]
    · simp [recurrence, ht]

/-- Composition across all preceding layers, including the evolving
per-seat block and ring view. Each batch operator projects to the same
single-seat operator, independently of other seats. -/
theorem network_invariant (steps : List ℕ) (init : Fin P → X)
    (packed : (Fin P → X) → ℕ → Fin P → X) (single : X → ℕ → X)
    (locality : ∀ state l s, packed state l s = single (state s) l) (s : Fin P) :
    steps.foldl packed init s = steps.foldl single (init s) := by
  induction steps generalizing init with
  | nil => rfl
  | cons l ls ih => rw [List.foldl_cons, ih, locality, List.foldl_cons]

end Determinism

section Residency

/-- Registers are allocated per thread for the entire entry point.
smem includes static and dynamic bytes, before 1 KiB CTA reserve. -/
def Fits (ctas regs smem : ℕ) :=
  ctas ≤ 32 ∧ ctas * 8 ≤ 64 ∧ regs ≤ 255 ∧ ctas * 256 * regs ≤ 65536 ∧
    smem ≤ 227 * 1024 ∧ ctas * (smem + 1024) ≤ 228 * 1024

theorem union_fits {ctas regs x y : ℕ} :
    Fits ctas regs (max x y) ↔ Fits ctas regs x ∧ Fits ctas regs y := by
  unfold Fits
  rw [← max_add_add_right, mul_max, max_le_iff, max_le_iff]
  constructor
  · rintro ⟨a, b, c, d, ⟨e, f⟩, g, h⟩
    exact ⟨⟨a, b, c, d, e, g⟩, a, b, c, d, f, h⟩
  · rintro ⟨⟨a, b, c, d, e, g⟩, _, _, _, _, f, h⟩
    exact ⟨a, b, c, d, ⟨e, f⟩, g, h⟩

theorem hopper_limits :
    Fits 4 64 (54 * 1024) ∧ Fits 3 80 (72 * 1024) ∧ Fits 2 80 (108 * 1024) ∧
    ¬ Fits 4 65 (54 * 1024) ∧ ¬ Fits 3 64 (108 * 1024) ∧ ¬ Fits 2 64 (5 * 36864) := by
  unfold Fits
  decide

/-- A certificate from the built image and the runtime occupancy query.
The arithmetic envelope alone cannot supply those fields. -/
structure Image where
  /-- Allocated 32-bit registers per thread. -/
  regs : ℕ
  /-- Total shared bytes per CTA, excluding the reserve. -/
  shared : ℕ
  /-- Stack frame bytes per thread. -/
  stack : ℕ
  /-- Local storage bytes per thread. -/
  localBytes : ℕ
  /-- Reported spill load bytes. -/
  spillLoads : ℕ
  /-- Reported spill store bytes. -/
  spillStores : ℕ
  /-- Code size including linked device helpers. -/
  textBytes : ℕ
  /-- Physical lines in the translation unit. -/
  lines : ℕ
  /-- Runtime occupancy result in CTAs per SM. -/
  resident : ℕ

/-- Deployment gate for a single compiled specialization. -/
def Accepted (img : Image) (ctas : ℕ) :=
  Fits ctas img.regs img.shared ∧ img.regs ≤ 80 ∧ 2 ≤ ctas ∧ ctas ≤ 4 ∧
    ctas ≤ img.resident ∧ img.lines < 7000 ∧ img.textBytes ≤ 512 * 1024 ∧
    img.stack + img.localBytes + img.spillLoads + img.spillStores = 0

theorem image_gate {img : Image} {ctas : ℕ} (h : Accepted img ctas) :
    132 * ctas ≤ 132 * img.resident ∧ img.stack = 0 ∧ img.localBytes = 0 ∧
    img.spillLoads = 0 ∧ img.spillStores = 0 ∧ img.textBytes ≤ 524288 := by
  unfold Accepted at h
  omega

end Residency

section Pricing

/-- Per-rank resource demands and additional non-overlapped time.
Peak rates are in bytes or operations per microsecond. -/
structure Quote where
  /-- HBM bytes transferred. -/
  bytes : ℕ
  /-- BF16-equivalent operation count. -/
  ops16 : ℕ
  /-- FP8 or INT8 equivalent operation count. -/
  ops8 : ℕ
  /-- Additional microseconds including synchronization and peer costs. -/
  overhead : ℕ

noncomputable section

/-- Ideal overlap at an effective fraction of all three supplied peaks.
A scenario, not a prediction of achieved utilization. -/
def draft (q : Quote) (eff : ℝ) : ℝ :=
  q.overhead + max (q.bytes / (3350000 : ℝ))
    (max (q.ops16 / (989000000 : ℝ)) (q.ops8 / (1979000000 : ℝ))) / eff

theorem draft_floor (q : Quote) {eff : ℝ} (lo : 0 < eff) (hi : eff ≤ 1) :
    q.overhead + q.bytes / (3350000 : ℝ) ≤ draft q eff := by
  unfold draft
  apply add_le_add le_rfl
  rw [le_div_iff₀ lo]
  exact (mul_le_of_le_one_right (by positivity) hi).trans (le_max_left _ _)

/-- Replace the block fee for a *particular* P and k. Reprice at each
candidate, without projecting a k-dependent price onto a single slope. -/
def repriced (p : Prices) (q : Quote) {eff : ℝ} (h : 0 < eff) : Prices :=
  { p with
    start := draft q eff
    marginal := 0
    marginal_nn := le_rfl
    start_nn := by unfold draft; positivity }

/-- Homogeneous target price, including the last partially filled body. -/
def verifier (p : Prices) (capacityRows P k : ℕ) : ℝ :=
  p.base * bodies P (capacityRows / (k + 1)) + p.row * (P * (k + 1) : ℕ)

theorem single_wave_time (p : Prices) (q : Quote) {eff : ℝ} (h : 0 < eff)
    (cap : 8 ≤ B) (hp : 0 < P) (small : P ≤ 8) (hk : k ≤ 5) :
    stepTime (repriced p q h) (.block true) B 5 (flat P k) =
      verifier p B P k + if 0 < k then draft q eff else 0 := by
  have one : bodies P 8 = 1 := by
    unfold bodies MTPTileAndThroughput.passes
    omega
  rw [homogeneous_time _ _ (by omega) hk]
  by_cases pos : 0 < k
  · simp [capacity, min_eq_right cap, fee, pos, one, repriced, verifier, add_assoc]
  · simp [capacity, min_eq_right cap, fee, pos, repriced, verifier,
      bodies, MTPTileAndThroughput.passes]

/-- Exact scan and zero-surplus certificate for the depth-dependent ledger.
Survival may also be re-estimated for each arithmetic policy. -/
theorem depth_optimum (p : Prices) (q : ℕ → Quote) {eff : ℝ} (h : 0 < eff)
    (S : Fin P → ℕ → ℝ) (cap : 8 ≤ B) (hp : 0 < P) (small : P ≤ 8) :
    let cost := fun j => verifier p B P j + if 0 < j then draft (q j) eff else 0
    let reward := fun j => progress S (flat P j)
    let score := fun j => reward j / cost j
    let w := select score 5
    w ≤ 5 ∧ (∀ j ≤ 5, score j ≤ score w) ∧ (∀ j < w, score j < score w) ∧
      (∀ j ≤ 5, reward j - score w * cost j ≤ 0) := by
  intro cost reward score w
  have ht (j : ℕ) (hj : j ≤ 5) : 0 < cost j := by
    unfold cost
    rw [← single_wave_time p (q j) h cap hp small hj]
    exact step_positive _ _ (by omega) hp (fun _ => hj)
  obtain ⟨hw, hm, he⟩ := select_spec score 5
  exact ⟨hw, hm, he, (dinkelbach reward cost ht w).mp hm⟩

/-- At fixed positive depth, compare to zero depth. S is pooled expected
accepted proposals. V includes all target bodies and follow work. -/
theorem break_even {S V V₀ T : ℝ} (hp : 0 < P) (base : 0 < V₀) (pos : 0 < V + T) :
    (P : ℝ) / V₀ < (P + S) / (V + T) ↔ T < S * V₀ / P - (V - V₀) := by
  rw [div_lt_div_iff₀ base pos, lt_sub_iff_add_lt, lt_div_iff₀ (by positivity)]
  constructor <;> intro h <;> linarith

theorem rate_gain {reward V old new : ℝ} (a : 0 < V + old) (b : 0 < V + new) :
    reward / (V + new) - reward / (V + old) =
      reward * (old - new) / ((V + new) * (V + old)) := by
  field_simp
  ring

end

/-- Illustrative 32-row verifier, 8 seats. Conditional acceptance n/8
makes all five survival terms exactly representable in Q20. -/
def exampleReward (n j : ℕ) :=
  8 * ∑ i ∈ range (j + 1), n ^ i * 2 ^ (20 - 3 * i)

/-- Illustrative constant-price block arm with no draft charge at depth zero. -/
def exampleTime (feeUs j : ℕ) :=
  6000 * bodies 8 (32 / (j + 1)) + 300 * 8 * (j + 1) + if j = 0 then 0 else feeUs

/-- Q20 progress agrees exactly with Track 112 on the witness family. -/
theorem example_progress (n j : ℕ) (hj : j ≤ 5) :
    (exampleReward n j : ℝ) / 2 ^ 20 =
      progress (fun _ : Fin 8 => fun t => ((n : ℝ) / 8) ^ t) (flat 8 j) := by
  rw [pooled_progress]
  interval_cases j <;> norm_num [exampleReward, sum_range_succ] <;> ring

theorem eight_seats :
    integerScan (exampleReward 5) (exampleTime 8690) 5 = 0 ∧
    integerScan (exampleReward 5) (exampleTime 2500) 5 = 2 ∧
    integerScan (exampleReward 6) (exampleTime 8690) 5 = 0 ∧
    integerScan (exampleReward 6) (exampleTime 2500) 5 = 3 := by decide

theorem example_exact (n feeUs : ℕ) :
    integerScan (exampleReward n) (exampleTime feeUs) 5 =
      select (fun j => (exampleReward n j : ℝ) / 2 ^ 20 / exampleTime feeUs j) 5 := by
  apply integer_scan_exact
  intro j _
  unfold exampleTime
  positivity

/-- With an eight-row verifier at eight seats, even perfect acceptance
cannot beat zero if the draft costs anything. -/
theorem saturated {base row T reward : ℝ} (hb : 0 < base) (hr : 0 ≤ row)
    (ht : 0 < T) (hk : k ≤ 5) (bound : reward ≤ 8 * (k + 1 : ℝ)) :
    reward / (base * bodies 8 (8 / (k + 1)) + row * (8 * (k + 1)) + T) <
      8 / (base + row * 8) := by
  have groups : k + 1 ≤ bodies 8 (8 / (k + 1)) := by
    interval_cases k <;> decide
  have le : (k : ℝ) + 1 ≤ bodies 8 (8 / (k + 1)) := by exact_mod_cast groups
  rw [div_lt_div_iff₀ (by positivity) (by positivity)]
  apply (mul_le_mul_of_nonneg_right bound (by positivity)).trans_lt
  nlinarith [mul_le_mul_of_nonneg_left le hb.le]

end Pricing

end MLResearch.DSparkSingleKernelOptimality
