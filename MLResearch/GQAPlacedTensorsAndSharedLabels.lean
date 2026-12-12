/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Data.Nat.Choose.Multinomial
import Mathlib.Data.Sym.Card
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Topology.Instances.Matrix

/-!
# Placed GQA tensors and shared labels

One KV owner serves L = GM rows. The four test legs are separate even when two
sites coincide. All ranks and limits are over the reals. The spatial statements
take spectral-flat laws as hypotheses. A bond carries a log dimension in bits.
-/

namespace MLResearch.GQAPlacedTensorsAndSharedLabels

noncomputable section

open Filter Topology
open scoped Real

variable {L a N c : ℕ}

/-- Coordinate of a standard basis vector. -/
def hit {A : Type} [DecidableEq A] (x y : A) : ℝ := if x = y then 1 else 0

/-- Coefficient of the tested score form, expanded over the three summation indices. -/
def scoreCoeff (q : Fin L × Fin a) (k : Fin N × Fin a) (z : Fin L × Fin N) : ℝ :=
  ∑ i, ∑ j, ∑ t, hit q (i, t) * hit k (j, t) * hit z (i, j)

/-- Matrix multiplication shares precisely the row, contraction and column labels. -/
theorem score_coeff_indicator (q : Fin L × Fin a) (k : Fin N × Fin a) (z : Fin L × Fin N) :
    scoreCoeff q k z = hit q.1 z.1 * hit q.2 k.2 * hit k.1 z.2 := by
  simp [scoreCoeff, hit, Prod.ext_iff, ite_and, mul_ite, eq_comm]
  split_ifs <;> rfl

/-- Row index of the alternating flattening. -/
abbrev QV (L a N c : ℕ) := (Fin L × Fin a) × (Fin N × Fin c)

/-- Column index of the alternating flattening. -/
abbrev KZ (L a N c : ℕ) := (Fin N × Fin a) × (Fin L × Fin c)

/-- The four independent test legs in Q, K, V, Z order. -/
abbrev Four (L a N c : ℕ) :=
  (Fin L × Fin a) → (Fin N × Fin a) → (Fin N × Fin c) → (Fin L × Fin c) → ℝ

/-- Each summand is a product of four coordinate functionals. -/
def linearGQA (L a N c : ℕ) : Four L a N c := fun q k v z =>
  ∑ t : QV L a N c, hit q t.1 * hit k (t.2.1, t.1.2) * hit v t.2 * hit z (t.1.1, t.2.2)

/-- The four factors are the QK, KV, VZ and ZQ shared-index diagonals. -/
theorem linear_gqa_coeff_indicator (q : Fin L × Fin a) (k : Fin N × Fin a)
    (v : Fin N × Fin c) (z : Fin L × Fin c) :
    linearGQA L a N c q k v z =
      hit q.2 k.2 * hit k.1 v.1 * hit v.2 z.2 * hit z.1 q.1 := by
  unfold linearGQA
  rw [Finset.sum_eq_single (q, v)]
  · simp [hit, Prod.ext_iff, ite_and, mul_ite, eq_comm]
  · intro t _ ht
    by_cases hq : q = t.1
    · have hv : v ≠ t.2 := fun hv => ht (Prod.ext hq.symm hv.symm)
      simp [hit, hv]
    · simp [hit, hq]
  · simp

/-- Send ((i, α), (j, β)) to ((j, α), (i, β)). -/
def alternating (L a N c : ℕ) : QV L a N c ≃ KZ L a N c where
  toFun t := ((t.2.1, t.1.2), (t.1.1, t.2.2))
  invFun t := ((t.2.1, t.1.2), (t.1.1, t.2.2))
  left_inv _ := rfl
  right_inv _ := rfl

/-- Group the two alternating pairs of legs into matrix indices. -/
def flatten (T : Four L a N c) : Matrix (QV L a N c) (KZ L a N c) ℝ :=
  Matrix.of fun x y => T x.1 y.1 x.2 y.2

private theorem identity_minor (L a N c : ℕ) :
    (flatten (linearGQA L a N c)).submatrix id (alternating L a N c) = 1 := by
  ext x y
  simp only [Matrix.submatrix_apply, flatten, Matrix.of_apply, id_eq,
    linear_gqa_coeff_indicator, alternating, Equiv.coe_fn_mk, Matrix.one_apply, hit,
    Prod.ext_iff]
  split_ifs <;> simp_all

/-- After the explicit column permutation the entire flattening is the identity. -/
theorem linear_gqa_alternating_perm (L a N c : ℕ) :
    (flatten (linearGQA L a N c)).submatrix id (alternating L a N c) = 1 ∧
    (flatten (linearGQA L a N c)).rank = L * a * N * c := by
  refine ⟨identity_minor .., ?_⟩
  rw [← Matrix.rank_submatrix _ (Equiv.refl _) (alternating L a N c),
    show ⇑(Equiv.refl (QV L a N c)) = id from rfl, identity_minor, Matrix.rank_one]
  simp [QV, mul_assoc]

/-- Width at most r allows zero summands. Each term separates all four legs. -/
def CPAtMost (T : Four L a N c) (r : ℕ) : Prop :=
  ∃ (Q : Fin r → Fin L × Fin a → ℝ) (K : Fin r → Fin N × Fin a → ℝ)
    (V : Fin r → Fin N × Fin c → ℝ) (Z : Fin r → Fin L × Fin c → ℝ),
    ∀ q k v z, T q k v z = ∑ i, Q i q * K i k * V i v * Z i z

private theorem flatten_bound {T : Four L a N c} {r : ℕ} (h : CPAtMost T r) :
    (flatten T).rank ≤ r := by
  obtain ⟨Q, K, V, Z, h⟩ := h
  let A : Matrix (QV L a N c) (Fin r) ℝ := Matrix.of fun x i => Q i x.1 * V i x.2
  let B : Matrix (Fin r) (KZ L a N c) ℝ := Matrix.of fun i y => K i y.1 * Z i y.2
  have he : flatten T = A * B := by
    ext x y
    simp only [flatten, Matrix.of_apply, h, Matrix.mul_apply, A, B]
    exact Finset.sum_congr rfl fun _ _ => by ring
  rw [he]
  exact (Matrix.rank_mul_le_left A B).trans (by simpa using A.rank_le_card_width)

/-- The least CP width is LaNc. Taking L = GM gives GMN times the two head widths. -/
theorem linear_gqa_cp_rank (L a N c : ℕ) :
    IsLeast {r | CPAtMost (linearGQA L a N c) r} (L * a * N * c) := by
  let e : Fin (L * a * N * c) ≃ QV L a N c :=
    (Fintype.equivFinOfCardEq (by simp [QV, mul_assoc])).symm
  constructor
  · refine ⟨fun i q => hit q (e i).1, fun i k => hit k ((e i).2.1, (e i).1.2),
      fun i v => hit v (e i).2, fun i z => hit z ((e i).1.1, (e i).2.2), ?_⟩
    intro q k v z
    exact (e.sum_comp (fun t => hit q t.1 * hit k (t.2.1, t.1.2) *
      hit v t.2 * hit z (t.1.1, t.2.2))).symm
  · intro r hr
    rw [← (linear_gqa_alternating_perm L a N c).2]
    exact flatten_bound hr

/-- A convergent sequence of CP decompositions eventually has a nonsingular
alternating flattening. The constant sequence at the CP optimum attains the bound. -/
theorem linear_gqa_border_flattening {r : ℕ} (T : ℕ → Four L a N c)
    (h : ∀ n, CPAtMost (T n) r) (ht : Tendsto T atTop (𝓝 (linearGQA L a N c))) :
    L * a * N * c ≤ r := by
  let M := fun t : Four L a N c => (flatten t).submatrix id (alternating L a N c)
  have hc : Continuous M := by
    apply continuous_matrix
    intro i j
    simp only [M, Matrix.submatrix_apply, flatten, Matrix.of_apply]
    fun_prop
  have hd : (M (linearGQA L a N c)).det ≠ 0 := by simp [M, identity_minor]
  obtain ⟨n, hn⟩ := ((hc.matrix_det.tendsto _ |>.comp ht).eventually_ne hd).exists
  have hr : (M (T n)).rank = Fintype.card (QV L a N c) := Matrix.rank_of_det_ne_zero hn
  have hb : (M (T n)).rank ≤ r :=
    (Matrix.rank_submatrix_le _ _ _).trans (flatten_bound (h n))
  rw [hr] at hb
  simpa [QV, mul_assoc] using hb

/-! ## Classical arithmetic and polynomial features -/

/-- Classical matrix product with inner dimension n. Each dot has n multiplies
and n − 1 additions. Empty sums take no arithmetic. -/
def gemm (m n p : ℕ) := m * p * (n + (n - 1))

/-- Exact operation counts for scores first and statistic first. -/
theorem classical_flops (L a N c : ℕ) :
    gemm L a N + gemm L N c = L * N * (2 * a - 1) + L * c * (2 * N - 1) ∧
    gemm a N c + gemm L a c = a * c * (2 * N - 1) + L * c * (2 * a - 1) := by
  have h (n : ℕ) : n + (n - 1) = 2 * n - 1 := by omega
  simp [gemm, h]

/-- Comparing the two multiply-add counts with the lower-order corrections dropped. -/
theorem leading_crossover (L a N c : ℕ) :
    a * c * (2 * N) + L * c * (2 * a) < L * N * (2 * a) + L * c * (2 * N) ↔
      a * c * (N + L) < L * N * (a + c) := by
  constructor <;> intro h <;> linarith

/-- For dense QFN prefill both cost models switch at token 139. -/
theorem qfn_prefill (N : ℕ) :
    (256 * 256 * (N + 12 * N) < 12 * N * N * (256 + 256) ↔ 139 ≤ N) ∧
    (gemm 256 N 256 + gemm (12 * N) 256 256 <
      gemm (12 * N) 256 N + gemm (12 * N) N 256 ↔ 139 ≤ N) := by
  by_cases h : N = 0
  · simp [h, gemm]
  have hs : N - 1 + 1 = N := by omega
  simp only [gemm]
  by_cases hn : 139 ≤ N
  · have h₁ := Nat.mul_le_mul_left N hn
    have h₂ := congrArg (N * ·) hs
    constructor <;> simp only [hn, iff_true] <;> norm_num at * <;> nlinarith
  · have h₁ := Nat.mul_le_mul_left N (show N ≤ 138 by omega)
    have h₂ := congrArg (N * ·) hs
    constructor <;> simp only [hn, iff_false, not_lt] <;> norm_num at * <;> nlinarith

/-- At L = 12, some context length favors a full rebuild at leading order
exactly for positive widths below 24. -/
theorem qfn_decode {d : ℕ} (hd : 0 < d) :
    (∃ n : ℕ, d * d * (n + 12) < 12 * n * (d + d)) ↔ d < 24 := by
  have h (n : ℕ) : d * d * (n + 12) < 12 * n * (d + d) ↔ d * (n + 12) < 24 * n := by
    rw [← Nat.mul_lt_mul_left hd (b := d * (n + 12)) (c := 24 * n)]
    ring_nf
  simp only [h]
  constructor
  · rintro ⟨n, hn⟩
    by_contra! he
    nlinarith
  · intro he
    exact ⟨12 * d + 1, by nlinarith⟩

/-- A monomial is an unordered multiset of p variable indices, with repetition.
One extra padding index counts all degrees through p. -/
theorem homogeneous_feature_card (a p : ℕ) :
    Fintype.card (Sym (Fin a) p) = (a + p - 1).choose p ∧
    Fintype.card (Sym (Option (Fin a)) p) = (a + p).choose p := by
  simp [Sym.card_sym_eq_choose, Nat.succ_add]

/-- The multinomial lift places all multiplicities on the key side. -/
theorem homogeneous_feature_lift (q k : Fin a → ℝ) (p : ℕ) :
    (∑ i, q i * k i) ^ p = ∑ s : Sym (Fin a) p,
      (s.val.map q).prod * (s.val.countPerms * (s.val.map k).prod) := by
  rw [Finset.sum_pow, Finset.sym_univ]
  apply Finset.sum_congr rfl
  intro s _
  rw [Multiset.prod_map_mul]
  ring

/-- Exactly quadratic versus through quadratic, with 256 numerator lanes
and one denominator. The last bounds certify rounding to 32.5 MiB. -/
theorem qfn_quadratic_state :
    Fintype.card (Sym (Fin 256) 2) = 32896 ∧
    Fintype.card (Sym (Option (Fin 256)) 2) = 33153 ∧
    1 + 256 + 32896 = 33153 ∧ 33153 * 257 = 8520321 ∧
    3245 * 2^20 < 100 * (4 * 8520321) ∧ 100 * (4 * 8520321) < 3255 * 2^20 := by
  rw [(homogeneous_feature_card 256 2).1, (homogeneous_feature_card 256 2).2]
  norm_num [Nat.choose_two_right]

/-! ## Numerical retrieval -/

/-- Pull back a table of real rows along the request map, keeping each lane. -/
def retrieve {I J : Type} (f : I → J) (c : ℕ) :
    (J × Fin c → ℝ) →ₗ[ℝ] (I × Fin c → ℝ) where
  toFun v i := v (f i.1, i.2)
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

/-- Restricting the input to the requested records gives an explicit linear
bijection from tables on im f × Fin c onto the output range. -/
theorem retrieval_rank (f : Fin L → Fin N) (c : ℕ) :
    Module.finrank ℝ (LinearMap.range (retrieve f c)) = c * Fintype.card (Set.range f) := by
  classical
  let g := Set.rangeFactorization f
  have inj : Function.Injective (retrieve g c) := by
    intro x y h
    funext ⟨j, b⟩
    obtain ⟨i, rfl⟩ := Set.rangeFactorization_surjective (f := f) j
    exact congrFun h (i, b)
  have he : LinearMap.range (retrieve f c) = LinearMap.range (retrieve g c) := by
    ext v
    constructor
    · rintro ⟨x, rfl⟩
      exact ⟨fun j => x (j.1.val, j.2), rfl⟩
    · rintro ⟨y, rfl⟩
      refine ⟨fun j => if hj : j.1 ∈ Set.range f then y (⟨j.1, hj⟩, j.2) else 0, ?_⟩
      funext i
      simp [retrieve, g, Set.rangeFactorization]
  rw [he, ← (LinearEquiv.ofInjective _ inj).finrank_eq, Module.finrank_pi]
  simp [mul_comm]

/-! ## Spatial value of independent shared labels -/

variable {X : Type} [PseudoMetricSpace X] [DecidableEq X]

/-- Base-two log dimension. Spectral laws are used only for positive dimensions. -/
def bits (n : ℕ) := Real.log n / Real.log 2

/-- A multiset represents a tensor product on independent coordinates. Labels
with the same endpoints still count separately. -/
abbrev Labels (X : Type) := Multiset (Finset X × ℕ)

/-- One d-way choice copied at the sites in S. -/
def D (S : Finset X) (d : ℕ) : Labels X := {(S, d)}

/-- The shared-label part of a spectral flat. The additive homomorphism sends
disjoint tensor products to sums, including the empty product to zero. -/
structure Flat (X : Type) [PseudoMetricSpace X] [DecidableEq X] where
  /-- Spatial width of a set of sites. -/
  width : Finset X → ℝ
  /-- A segment has width equal to its length. -/
  pair : ∀ x y, width {x, y} = dist x y
  /-- Spectral weight on independent shared labels. -/
  P : Labels X →+ ℝ
  /-- Normalization for one shared label. -/
  diag : ∀ S d, 0 < d → P (D S d) = width S * bits d

/-- Independent labels in graph order for a single four-cycle. -/
def cycleLabels (q k v z : X) (L a N c : ℕ) : Labels X :=
  D {q, k} a + D {k, v} N + D {v, z} c + D {z, q} L

/-- Exact cost of the three shared labels of the score form. -/
theorem score_weight (F : Flat X) (q k z : X) (hL : 0 < L) (ha : 0 < a) (hN : 0 < N) :
    F.P (D {q, z} L + D {q, k} a + D {k, z} N) =
      dist q z * bits L + dist q k * bits a + dist k z * bits N := by
  rw [map_add, map_add, F.diag _ _ hL, F.diag _ _ ha, F.diag _ _ hN, F.pair, F.pair, F.pair]

/-- Exact spatial value of the four-cycle in arbitrary placement. -/
theorem linear_gqa_weight (F : Flat X) (q k v z : X)
    (hL : 0 < L) (ha : 0 < a) (hN : 0 < N) (hc : 0 < c) :
    F.P (cycleLabels q k v z L a N c) =
      dist q k * bits a + dist k v * bits N + dist v z * bits c + dist z q * bits L := by
  simp only [cycleLabels, map_add, F.diag _ _ hL, F.diag _ _ ha, F.diag _ _ hN,
    F.diag _ _ hc, F.pair]

/-- Co-locating queries with outputs and keys with values removes both row lengths. -/
theorem linear_gqa_colocated (F : Flat X) (q k : X)
    (hL : 0 < L) (ha : 0 < a) (hN : 0 < N) (hc : 0 < c) :
    F.P (cycleLabels q k k q L a N c) = dist q k * bits (a * c) := by
  rw [linear_gqa_weight F _ _ _ _ hL ha hN hc, dist_self, dist_self, dist_comm k q]
  unfold bits
  rw [Nat.cast_mul, Real.log_mul (by positivity) (by positivity)]
  ring

/-- One grouped output per distinct requesting site. An empty set of
requests imposes no condition on that record. -/
def recordCopy {d : ℕ} (H : Finset X) (v : Fin d) (y : X → Fin d) : ℝ :=
  if ∀ x ∈ H, y x = v then 1 else 0

/-- A table entry is one precisely when every requested record agrees.
Factoring it leaves one independent alphabet diagonal per used record. -/
theorem retrieval_table_diagonal (F : Flat X) (B c : ℕ) (source : Fin N → X)
    (H : Fin N → Finset X) (v : Fin N → Fin (2 ^ (B * c)))
    (y : Fin N → X → Fin (2 ^ (B * c))) :
    let used := Finset.univ.filter (fun j => (H j).Nonempty)
    (if ∀ j, ∀ x ∈ H j, y j x = v j then (1 : ℝ) else 0) =
      ∏ j ∈ used, recordCopy (H j) (v j) (y j) ∧
    F.P (∑ j ∈ used, D (insert (source j) (H j)) (2 ^ (B * c))) =
      (B : ℝ) * c * ∑ j ∈ used, F.width (insert (source j) (H j)) := by
  intro used
  constructor
  · unfold recordCopy
    rw [Finset.prod_boole]
    have h : (∀ j ∈ used, ∀ x ∈ H j, y j x = v j) ↔ ∀ j, ∀ x ∈ H j, y j x = v j :=
      ⟨fun h j x hx => h j (Finset.mem_filter.mpr ⟨Finset.mem_univ _, x, hx⟩) x hx,
       fun h j _ => h j⟩
    simp only [h]
  · have hb : bits (2 ^ (B * c)) = (B : ℝ) * c := by
      have hp : 0 < Real.log 2 := Real.log_pos (by norm_num)
      simp only [bits, Nat.cast_pow, Nat.cast_ofNat, Real.log_pow, Nat.cast_mul]
      exact mul_div_cancel_right₀ _ hp.ne'
    rw [map_sum, Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by rw [F.diag _ _ (by positivity), hb, mul_comm]

/-! ## Branch sums with a common ambient placement -/

/-- On a fixed coordinate space A, Local specifies the allowed coordinate
projections. The upper law uses an arbitrary common bound on the summands. -/
structure Spectrum (A : Type) (Local : (A → Prop) → Prop) (width : ℝ) where
  /-- Spectral weight on tensors with this fixed coordinate space. -/
  P : (A → ℝ) → ℝ
  /-- Coordinate projections cannot increase the weight. -/
  mono : ∀ (T : A → ℝ) (p : A → Prop) [DecidablePred p], Local p →
    P (fun x => if p x then T x else 0) ≤ P T
  /-- Spectral sum bound for a nonempty family. -/
  branches : ∀ {I : Type} (s : Finset I) (T : I → A → ℝ) (w : ℝ), s.Nonempty →
    (∀ i ∈ s, P (T i) ≤ w) → P (∑ i ∈ s, T i) ≤ w + width * bits s.card

variable {G M : ℕ}

/-- Coordinates for separated heads. Each head has an extra inactive
coordinate on each of its two legs. K and V occur just once. -/
structure HeadIndex (G M a N c : ℕ) where
  /-- Query coordinates indexed by head. -/
  q : Fin G → Option (Fin M × Fin a)
  /-- Shared key coordinate. -/
  k : Fin N × Fin a
  /-- Shared value coordinate. -/
  v : Fin N × Fin c
  /-- Output test coordinates indexed by head. -/
  z : Fin G → Option (Fin M × Fin c)

/-- Projecting one query leg onto its active block is a local restriction. -/
def headMask (p : HeadIndex G M a N c → Prop) : Prop :=
  ∃ i, p = fun x => x.q i ≠ none

/-- A padded four-cycle, with all other heads in their inactive coordinates. -/
def headTerm (g : Fin G) (x : HeadIndex G M a N c) : ℝ :=
  if ∀ i, i ≠ g → x.q i = none ∧ x.z i = none then
    match x.q g, x.z g with
    | some q, some z => linearGQA M a N c q x.k x.v z
    | _, _ => 0
  else 0

/-- For a flat identifying the padded cycles with their independent labels,
a one-leg projection gives the lower bound. The upper bound charges one
global branch choice, without presuming a readable tag on every leg. -/
theorem separated_heads (F : Flat X) (q z : Fin G → X) (k v : X)
    (hG : 0 < G) (hM : 0 < M) (ha : 0 < a) (hN : 0 < N) (hc : 0 < c)
    (P : Spectrum (HeadIndex G M a N c) headMask
      (F.width (insert k (insert v (Finset.univ.image q ∪ Finset.univ.image z)))))
    (pad : ∀ g, P.P (headTerm g) = F.P (cycleLabels (q g) k v (z g) M a N c)) :
    let w := fun g => dist (q g) k * bits a + dist k v * bits N +
      dist v (z g) * bits c + dist (z g) (q g) * bits M
    let peak := (Finset.univ.image w).max' (Finset.image_nonempty.mpr
      ⟨⟨0, hG⟩, Finset.mem_univ _⟩)
    let S := insert k (insert v (Finset.univ.image q ∪ Finset.univ.image z))
    let T : HeadIndex G M a N c → ℝ := ∑ g : Fin G, headTerm g
    peak ≤ P.P T ∧ P.P T ≤ peak + F.width S * bits G := by
  intro w peak S T
  have hp (g : Fin G) : P.P (headTerm g) = w g :=
    (pad g).trans (linear_gqa_weight F _ _ _ _ hM ha hN hc)
  have hm (g : Fin G) :
      (fun x : HeadIndex G M a N c => if x.q g ≠ none then T x else 0) = headTerm g := by
    funext x
    by_cases hg : x.q g = none
    · simp [hg, headTerm]
    simp only [hg, ne_eq, not_false_eq_true, ite_true]
    unfold T
    rw [Finset.sum_apply, Finset.sum_eq_single g]
    · intro i _ hi
      unfold headTerm
      rw [ite_eq_right_iff]
      exact fun h => (hg (h g (Ne.symm hi)).1).elim
    · simp
  constructor
  · obtain ⟨g, _, he⟩ := Finset.mem_image.mp (Finset.max'_mem (Finset.univ.image w)
      (Finset.image_nonempty.mpr ⟨⟨0, hG⟩, Finset.mem_univ _⟩))
    have h := P.mono T (fun x => x.q g ≠ none) ⟨g, rfl⟩
    rw [hm, hp, he] at h
    exact h
  · have h := P.branches Finset.univ headTerm peak ⟨⟨0, hG⟩, Finset.mem_univ _⟩
      (fun g hg => (hp g).le.trans (Finset.le_max' _ _ (Finset.mem_image_of_mem w hg)))
    simpa only [Finset.card_univ, Fintype.card_fin] using h

/-! ## Every bipartition of the generalized little CW tensor

Write d = m + 2. Represent an arbitrary cut by the two summands of A ⊕ B.
For a subset of a fixed party set these can be the subset and its complement.
-/

variable {I A B : Type} [Fintype I] [Fintype A] [Fintype B] {m : ℕ}

/-- Vacuum, star and m colors, respectively none, some none and some (some j). -/
abbrev Letter (m : ℕ) := Option (Option (Fin m))

/-- Sites carrying non-vacuum symbols. -/
def active (x : I → Letter m) := Finset.univ.filter fun i => x i ≠ none

private def occ (x : I → Letter m) (n : ℕ) (t : Option (Fin m)) : ℝ :=
  hit (active x).card n * if ∀ i, x i ≠ none → x i = some t then 1 else 0

/-- One star at any site, or exactly two copies of one color. Coefficients
are indexed by the full product basis, including the all-vacuum configuration. -/
def manyPartyCW (x : I → Letter m) : ℝ := occ x 1 none + ∑ j, occ x 2 (some j)

private def vacuum (x : I → Letter m) := hit (active x).card 0

private theorem occ_zero (x : I → Letter m) (t : Option (Fin m)) : occ x 0 t = vacuum x := by
  by_cases h : (active x).card = 0
  · have he : ∀ i, x i ≠ none → x i = some t := by
      intro i hi
      have hm : i ∈ active x := Finset.mem_filter.mpr ⟨Finset.mem_univ _, hi⟩
      rw [Finset.card_eq_zero.mp h] at hm
      exact (Finset.notMem_empty _ hm).elim
    rw [occ, vacuum, ite_eq_left he, mul_one]
  · simp [occ, vacuum, hit, h]

private theorem active_sum (x : A → Letter m) (y : B → Letter m) :
    (active (Sum.elim x y)).card = (active x).card + (active y).card := by
  have h {J : Type} [Fintype J] (z : J → Letter m) :
      (active z).card = ∑ i, if z i ≠ none then 1 else 0 := by
    rw [Finset.sum_boole, Nat.cast_id]
    rfl
  rw [h, h x, h y, Fintype.sum_sum_type]
  rfl

private theorem split_occ (x : A → Letter m) (y : B → Letter m) (t : Option (Fin m)) :
    occ (Sum.elim x y) 1 t = vacuum x * occ y 1 t + occ x 1 t * vacuum y ∧
    occ (Sum.elim x y) 2 t =
      vacuum x * occ y 2 t + occ x 2 t * vacuum y + occ x 1 t * occ y 1 t := by
  have h₁ (u v : ℕ) : hit (u + v) 1 = hit u 0 * hit v 1 + hit u 1 * hit v 0 := by
    unfold hit
    split_ifs <;> first | omega | norm_num
  have h₂ (u v : ℕ) : hit (u + v) 2 =
      hit u 0 * hit v 2 + hit u 2 * hit v 0 + hit u 1 * hit v 1 := by
    unfold hit
    split_ifs <;> first | omega | norm_num
  rw [← occ_zero x t, ← occ_zero y t]
  simp only [occ, active_sum, Sum.forall, Sum.elim_inl, Sum.elim_inr, h₁, h₂]
  split_ifs <;> first | tauto | constructor <;> ring

/-- The columns on each side are vacuum, internal CW and single-color excitations. -/
def cutColumn (x : I → Letter m) : Letter m → ℝ
  | none => vacuum x
  | some none => manyPartyCW x
  | some (some j) => occ x 1 (some j)

private def flipStar (m : ℕ) : Letter m ≃ Letter m := Equiv.swap none (some none)

/-- A full cut flattening, allowing any number of parties on either side. -/
def cutMatrix (T : (A ⊕ B → Letter m) → ℝ) : Matrix (A → Letter m) (B → Letter m) ℝ :=
  Matrix.of fun x y => T (Sum.elim x y)

private theorem cw_split (x : A → Letter m) (y : B → Letter m) :
    manyPartyCW (Sum.elim x y) = ∑ t, cutColumn x t * cutColumn y (flipStar m t) := by
  rw [Fintype.sum_option, Fintype.sum_option]
  simp only [flipStar, Equiv.swap_apply_def, reduceCtorEq, Option.some.injEq, ite_false,
    ite_true, cutColumn, manyPartyCW, (split_occ x y _).1, (split_occ x y _).2,
    Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul]
  ring

private def spike [DecidableEq I] (i : I) (t : Letter m) (k : I) : Letter m :=
  if k = i then t else none

private theorem spike_column [DecidableEq I] (i : I) (t u : Letter m) :
    cutColumn (spike i t) u = hit t u := by
  have h (s : Option (Fin m)) : active (spike i (some s)) = {i} := by
    ext k
    simp [active, spike]
  have he : active (spike i (none : Letter m)) = ∅ := by simp [active, spike]
  have hu (s r : Option (Fin m)) :
      (∀ k, spike i (some s) k ≠ none → spike i (some s) k = some r) ↔ s = r := by
    simp [spike]
  rcases t with _ | (_ | j) <;> rcases u with _ | (_ | l) <;>
    simp [cutColumn, vacuum, manyPartyCW, occ, h, he, hu, hit]

private theorem factor_rank {J K T : Type} [Fintype K] [Fintype T] [DecidableEq T]
    (M : Matrix J K ℝ) (f : J → T → ℝ) (g : K → T → ℝ)
    (fac : ∀ x y, M x y = ∑ t, f x t * g y t)
    (i : T → J) (j : T → K) (hi : ∀ t u, f (i t) u = hit t u)
    (hj : ∀ t u, g (j t) u = hit t u) : M.rank = Fintype.card T := by
  have hM : M = Matrix.of f * Matrix.of (fun t y => g y t) := by
    ext x y
    exact fac x y
  have he : M.submatrix i j = 1 := by
    ext x y
    simp [Matrix.submatrix_apply, fac, hi, hj, hit, mul_ite, Matrix.one_apply]
  apply le_antisymm
  · rw [hM]
    exact (Matrix.rank_mul_le_left _ _).trans (Matrix.rank_le_card_width _)
  · simpa only [he, Matrix.rank_one] using M.rank_submatrix_le i j

/-- Every nonempty cut has rank d. A single chosen site on either side
already gives a d by d permutation minor. -/
theorem many_party_cw_cut_rank (A B : Type) [Fintype A] [Fintype B]
    [Nonempty A] [Nonempty B] [DecidableEq B] (m : ℕ) :
    (cutMatrix (A := A) (B := B) (m := m) manyPartyCW).rank = m + 2 := by
  classical
  obtain ⟨a₀⟩ := ‹Nonempty A›
  obtain ⟨b₀⟩ := ‹Nonempty B›
  rw [factor_rank (cutMatrix manyPartyCW) cutColumn (fun y t => cutColumn y (flipStar m t)) cw_split
    (spike a₀) (fun t => spike b₀ (flipStar m t)) (spike_column a₀)
    (fun t u => by simp [spike_column, hit])]
  simp [Letter]

/-- The all-party diagonal has the same rank on every cut as the CW tensor. -/
theorem shared_diagonal_cut_rank (A B : Type) [Fintype A] [Fintype B]
    [Nonempty A] [Nonempty B] [DecidableEq B] (m : ℕ) :
    (cutMatrix (A := A) (B := B) (m := m)
      (fun x => ∑ t, if ∀ i, x i = t then 1 else 0)).rank = m + 2 := by
  let col {J : Type} [Fintype J] (x : J → Letter m) (t : Letter m) : ℝ :=
    if ∀ i, x i = t then 1 else 0
  have h {J : Type} [Fintype J] [Nonempty J] (t u : Letter m) :
      col (fun _ : J => t) u = hit t u := by simp [col, hit]
  refine (factor_rank _ col col ?_ (fun t _ => t) (fun t _ => t)
    (h (J := A)) (h (J := B))).trans (by simp [Letter])
  intro x y
  simp only [cutMatrix, Matrix.of_apply]
  apply Finset.sum_congr rfl
  intro t _
  simp [col, Sum.forall, ite_and, mul_ite]
  split_ifs <;> rfl

variable [DecidableEq I]

/-- One label read by exactly s, padded by vacuum off s. The embedding
chooses the local non-vacuum symbols used by the label. -/
def paddedLabel {n : ℕ} (s : Finset I) (e : Fin n ↪ Option (Fin m))
    (x : I → Letter m) : ℝ :=
  ∑ j, hit (active x) s * if ∀ i, x i ≠ none → x i = some (e j) then 1 else 0

private def starCode (m : ℕ) : Fin 1 ↪ Option (Fin m) :=
  ⟨fun _ => none, fun _ _ _ => Subsingleton.elim _ _⟩

private def colorCode (m : ℕ) : Fin m ↪ Option (Fin m) := ⟨some, fun _ _ h => Option.some.inj h⟩

private def pieces (I : Type) [Fintype I] :=
  (Finset.univ (α := I)).powersetCard 1 |>.disjSum (Finset.univ.powersetCard 2 : Finset (Finset I))

private def cwTerm (m : ℕ) (u : Finset I ⊕ Finset I) : (I → Letter m) → ℝ :=
  Sum.elim (fun s => paddedLabel s (starCode m)) (fun s => paddedLabel s (colorCode m)) u

private theorem cw_expansion :
    (manyPartyCW : (I → Letter m) → ℝ) = ∑ u ∈ pieces I, cwTerm m u := by
  funext x
  have he (n : ℕ) (t : Option (Fin m)) :
      (∑ s ∈ Finset.univ.powersetCard n,
        hit (active x) s * if ∀ i, x i ≠ none → x i = some t then 1 else 0) = occ x n t := by
    rw [← Finset.sum_mul]
    simp [occ, hit, Finset.sum_ite_eq]
  rw [Finset.sum_apply, pieces, Finset.sum_disjSum]
  simp only [cwTerm, Sum.elim_inl, Sum.elim_inr, paddedLabel, Fintype.sum_unique,
    starCode, colorCode, he]
  rw [Finset.sum_comm (s := Finset.univ.powersetCard 2)]
  simp only [he, manyPartyCW]
  rfl

/-- Any product of coordinate masks, including pinning all but two parties. -/
def boxMask (p : (I → Letter m) → Prop) : Prop :=
  ∃ r : I → Letter m → Prop, p = fun x => ∀ i, r i (x i)

/-- Each singleton costs zero and each unordered pair carries only m = d − 2
colors. The branch count is k + choose k 2, independent of the local dimension. -/
theorem many_party_cw_spectral_upper (F : Flat X) (pos : I → X) (hm : 0 < m)
    (hk : 3 ≤ Fintype.card I) {diam : ℝ} (hd : ∀ i j, dist (pos i) (pos j) ≤ diam)
    (P : Spectrum (I → Letter m) boxMask (F.width (Finset.univ.image pos)))
    (pad : ∀ {n : ℕ} (s : Finset I) (e : Fin n ↪ Option (Fin m)), s.Nonempty → 0 < n →
      P.P (paddedLabel s e) = F.P (D (s.image pos) n)) :
    P.P manyPartyCW ≤ diam * bits m +
      F.width (Finset.univ.image pos) *
        bits ((Fintype.card I).choose 2 + Fintype.card I) := by
  have hb : 0 ≤ bits m := div_nonneg
    (Real.log_nonneg (by exact_mod_cast hm)) (Real.log_nonneg (by norm_num))
  have hn : (pieces I).card = (Fintype.card I).choose 2 + Fintype.card I := by
    simp [pieces, Finset.card_disjSum, add_comm]
  have hs : (pieces I).Nonempty := Finset.card_pos.mp (by rw [hn]; omega)
  rw [cw_expansion, ← hn]
  apply P.branches _ _ _ hs
  intro u hu
  rcases Finset.mem_disjSum.mp hu with ⟨s, hs, rfl⟩ | ⟨s, hs, rfl⟩
  · obtain ⟨i, rfl⟩ := Finset.card_eq_one.mp (Finset.mem_powersetCard.mp hs).2
    simp only [cwTerm, Sum.elim_inl, pad _ _ (Finset.singleton_nonempty _) one_pos,
      F.diag _ _ one_pos]
    have h0 : bits 1 = 0 := by simp [bits]
    rw [h0, mul_zero]
    exact mul_nonneg (dist_nonneg.trans (hd i i)) hb
  · obtain ⟨i, j, _, rfl⟩ := Finset.card_eq_two.mp (Finset.mem_powersetCard.mp hs).2
    simp only [cwTerm, Sum.elim_inr, pad _ _ (Finset.insert_nonempty _ _) hm,
      F.diag _ _ hm, Finset.image_insert, Finset.image_singleton, F.pair]
    exact mul_le_mul_of_nonneg_right (hd i j) hb

private def pinned (a₀ : A) (b₀ : B) (x : A ⊕ B → Letter m) : Prop :=
  ∀ i, i ≠ Sum.inl a₀ → i ≠ Sum.inr b₀ → x i = none

/-- A two-party diagonal in permuted coordinates, with every spectator
pinned to vacuum. The permutation interchanges vacuum and star. -/
def pairLabel (a₀ : A) (b₀ : B) (x : A ⊕ B → Letter m) : ℝ := by
  classical
  exact if pinned a₀ b₀ x then hit (x (.inr b₀)) (flipStar m (x (.inl a₀))) else 0

/-- Restrict to any pair on opposite sides. Taking a farthest pair gives
the diameter lower bound. Only normalization on a padded diagonal is needed. -/
theorem many_party_cw_spectral_lower (F : Flat X) (pos : A ⊕ B → X)
    (P : Spectrum (A ⊕ B → Letter m) boxMask (F.width (Finset.univ.image pos)))
    (a₀ : A) (b₀ : B)
    (pad : P.P (pairLabel a₀ b₀) = F.P (D {pos (.inl a₀), pos (.inr b₀)} (m + 2))) :
    dist (pos (.inl a₀)) (pos (.inr b₀)) * bits (m + 2) ≤ P.P manyPartyCW := by
  classical
  have he : (fun x : A ⊕ B → Letter m => if pinned a₀ b₀ x then manyPartyCW x else 0) =
      pairLabel a₀ b₀ := by
    funext x
    unfold pairLabel
    split
    next h =>
      have hx : x = Sum.elim (spike a₀ (x (.inl a₀))) (spike b₀ (x (.inr b₀))) := by
        funext i
        cases i with
        | inl i =>
          by_cases hi : i = a₀
          · simp [spike, hi]
          · simpa [spike, hi] using h (.inl i) (by simp [hi]) (by simp)
        | inr i =>
          by_cases hi : i = b₀
          · simp [spike, hi]
          · simpa [spike, hi] using h (.inr i) (by simp) (by simp [hi])
      conv_lhs => rw [hx, cw_split]
      simp only [spike_column]
      rw [Finset.sum_eq_single (x (.inl a₀))]
      · simp [hit]
      · intro t _ ht
        simp [hit, Ne.symm ht]
      · simp
    next => rfl
  have h := P.mono manyPartyCW (pinned a₀ b₀)
    ⟨fun i t => i ≠ Sum.inl a₀ → i ≠ Sum.inr b₀ → t = none, rfl⟩
  rw [he, pad, F.diag _ _ (by omega), F.pair] at h
  exact h

/-- At fixed placement, the diameter sandwich determines the ratio to
the all-party diagonal as the local dimension tends to infinity. -/
theorem separation_limit {diam width C : ℝ} (hd : 0 < diam) (p : ℕ → ℝ)
    (lo : ∀ m, 0 < m → diam * bits (m + 2) ≤ p m)
    (hi : ∀ m, 0 < m → p m ≤ diam * bits m + C) :
    Tendsto (fun m => width * bits (m + 2) / p m) atTop (𝓝 (width / diam)) := by
  have ht : Tendsto (fun m => bits (m + 2)) atTop atTop :=
    (Real.tendsto_log_atTop.comp (tendsto_natCast_atTop_atTop.comp (tendsto_add_atTop_nat 2))
      ).atTop_div_const (Real.log_pos (by norm_num))
  have hq : Tendsto (fun m => p m / bits (m + 2)) atTop (𝓝 diam) := by
    have hu := (tendsto_const_nhds (x := diam)).add ((tendsto_const_nhds (x := C)).div_atTop ht)
    rw [add_zero] at hu
    apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hu
    · filter_upwards [eventually_gt_atTop 0, ht.eventually (eventually_gt_atTop 0)] with m hm hb
      exact (le_div_iff₀ hb).mpr (lo m hm)
    · filter_upwards [eventually_gt_atTop 0, ht.eventually (eventually_gt_atTop 0)] with m hm hb
      have hm' : bits m ≤ bits (m + 2) :=
        div_le_div_of_nonneg_right
          (Real.log_le_log (by positivity) (by exact_mod_cast Nat.le_add_right m 2))
          (Real.log_nonneg (by norm_num))
      rw [div_le_iff₀ hb, add_mul, div_mul_cancel₀ _ hb.ne']
      exact (hi m hm).trans (add_le_add_left (mul_le_mul_of_nonneg_left hm' hd.le) _)
  simpa only [Pi.div_def, div_div_eq_mul_div] using (tendsto_const_nhds (x := width)).div hq hd.ne'

/-! ## Regular polygons and terminal-only wires -/

private theorem sin_multiple (x : ℝ) (n : ℕ) :
    |Real.sin (n * x)| ≤ n * |Real.sin x| := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Nat.cast_succ, add_mul, one_mul, Real.sin_add, add_mul, one_mul]
    refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
    · rw [abs_mul]
      exact (mul_le_of_le_one_right (abs_nonneg _) (Real.abs_cos_le_one _)).trans ih
    · rw [abs_mul]
      exact mul_le_of_le_one_left (abs_nonneg _) (Real.abs_cos_le_one _)

private theorem sin_upper {x : ℝ} (hx : 0 ≤ x) : Real.sin x ≤ x := by
  by_cases h : x ≤ 1
  · have he := le_of_abs_le (Real.sin_bound (x := x) (by rwa [abs_of_nonneg hx]))
    rw [abs_of_nonneg hx] at he
    linarith [pow_le_pow_of_le_one hx h (by decide : 3 ≤ 5), pow_nonneg hx 3]
  exact (Real.sin_le_one _).trans (le_of_not_ge h)

/-- Half-perimeter divided by diameter for a regular 2n-gon, or an odd
n-gon after the double-angle cancellation. This includes an interior hub. -/
theorem regular_polygon_ratio (n : ℕ) (hn : 0 < n) :
    1 ≤ n * Real.sin (π / (2 * n)) ∧ n * Real.sin (π / (2 * n)) ≤ π / 2 := by
  have hp : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have he : (n : ℝ) * (π / (2 * n)) = π / 2 := by field_simp
  have hs : 0 ≤ Real.sin (π / (2 * n)) :=
    Real.sin_nonneg_of_nonneg_of_le_pi (by positivity)
      (div_le_self Real.pi_pos.le (by linarith))
  constructor
  · have h := sin_multiple (π / (2 * n)) n
    rwa [he, Real.sin_pi_div_two, abs_one, abs_of_nonneg hs] at h
  · exact (mul_le_mul_of_nonneg_left (sin_upper (by positivity)) (Nat.cast_nonneg n)).trans_eq he

private def indexGap (i j : ℕ) := i - j + (j - i)

/-- Chord metric of the rim, with none representing the hub. -/
def wireLength (R : ℝ) : Option (Fin G) → Option (Fin G) → ℝ
  | none, none => 0
  | some _, none | none, some _ => R
  | some i, some j => 2 * R * Real.sin ((π / G) * (indexGap i.val j.val : ℝ))

/-- Regular rim in the complex plane and a producer at the origin. -/
def hubSite (R : ℝ) : Option (Fin G) → ℂ
  | none => 0
  | some i => R * Complex.exp (Complex.I * ((2 * (π / G) * i.val : ℝ) : ℂ))

private theorem rim_dist {R : ℝ} (hr : 0 ≤ R) (i j : Fin G) (hij : j.val ≤ i.val) :
    dist (hubSite R (some i)) (hubSite R (some j)) = wireLength R (some i) (some j) := by
  let x := 2 * (π / G) * i.val
  let y := 2 * (π / G) * j.val
  have he : Complex.exp (Complex.I * x) - Complex.exp (Complex.I * y) =
      (Complex.exp (Complex.I * ((x - y : ℝ) : ℂ)) - 1) * Complex.exp (Complex.I * y) := by
    rw [sub_one_mul, ← Complex.exp_add, Complex.ofReal_sub, mul_sub, sub_add_cancel]
  have hg : (0 : ℝ) < G := by exact_mod_cast (Nat.zero_le j.val).trans_lt j.isLt
  have ha : (x - y) / 2 = π / G * (indexGap i.val j.val : ℝ) := by
    simp only [x, y, indexGap, Nat.sub_eq_zero_of_le hij, add_zero, Nat.cast_sub hij]
    ring
  have ht : (indexGap i.val j.val : ℝ) ≤ G := by
    exact_mod_cast (show indexGap i.val j.val ≤ G by unfold indexGap; omega)
  have hs : 0 ≤ Real.sin ((x - y) / 2) := by
    rw [ha]
    apply Real.sin_nonneg_of_nonneg_of_le_pi (by positivity)
    exact (mul_le_mul_of_nonneg_left ht (by positivity : 0 ≤ π / G)).trans_eq
      (div_mul_cancel₀ _ hg.ne')
  rw [dist_eq_norm, hubSite, hubSite, ← mul_sub, he, norm_mul, norm_mul,
    Complex.norm_exp_I_mul_ofReal, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hr,
    Complex.norm_exp_I_mul_ofReal_sub_one, Real.norm_eq_abs, abs_of_nonneg (by positivity),
    ha, wireLength]
  ring

/-- The length formula agrees with Euclidean distance even for nonadjacent rim sites. -/
theorem wire_length {R : ℝ} (hr : 0 ≤ R) (u v : Option (Fin G)) :
    dist (hubSite R u) (hubSite R v) = wireLength R u v := by
  cases u with
  | none =>
    cases v <;> simp [hubSite, wireLength, -Complex.ofReal_mul, Complex.norm_real, abs_of_nonneg hr]
  | some i =>
    cases v with
    | none => simp [hubSite, wireLength, -Complex.ofReal_mul, Complex.norm_real, abs_of_nonneg hr]
    | some j =>
      rcases le_total j.val i.val with h | h
      · exact rim_dist hr i j h
      rw [dist_comm, rim_dist hr j i h]
      simp [wireLength, indexGap, add_comm]

/-- Dual prices for the hub and the G singleton rim cuts. -/
def price (G : ℕ) (R : ℝ) : Option (Fin G) → ℝ
  | none => R * (1 - Real.sin (π / G))
  | some _ => R * Real.sin (π / G)

private theorem rim_angle (hG : 3 ≤ G) :
    0 ≤ π / G ∧ π / G ≤ π / 2 := by
  have hg : (3 : ℝ) ≤ G := by exact_mod_cast hG
  exact ⟨by positivity, div_le_div_of_nonneg_left Real.pi_pos.le zero_lt_two (by linarith)⟩

/-- Every non-loop edge covers its two endpoint prices. Hub edges are tight
and the shortest rim chord is attained at adjacent vertices. -/
theorem wire_dual_feasible {R : ℝ} (hG : 3 ≤ G) (hr : 0 ≤ R)
    (u v : Option (Fin G)) (hne : u ≠ v) :
    price G R u + price G R v ≤ wireLength R u v := by
  cases u with
  | none =>
    cases v with
    | none => exact (hne rfl).elim
    | some j => simp only [price, wireLength]; linarith
  | some i =>
    cases v with
    | none => simp only [price, wireLength]; linarith
    | some j =>
      have hij : i.val ≠ j.val := fun h => hne (congrArg some (Fin.ext h))
      let t := (indexGap i.val j.val : ℝ)
      have ht : 1 ≤ t := by
        change (1 : ℝ) ≤ (indexGap i.val j.val : ℝ)
        exact_mod_cast (show 1 ≤ indexGap i.val j.val by unfold indexGap; omega)
      have hu : t + 1 ≤ G := by
        change (indexGap i.val j.val : ℝ) + 1 ≤ G
        exact_mod_cast (show indexGap i.val j.val + 1 ≤ G by unfold indexGap; omega)
      obtain ⟨h0, hπ⟩ := rim_angle hG
      have h₁ := le_mul_of_one_le_right h0 ht
      have h₂ := mul_le_mul_of_nonneg_left hu h0
      rw [div_mul_cancel₀ _ (by positivity : (G : ℝ) ≠ 0)] at h₂
      have hs : Real.sin (π / G) ≤ Real.sin (π / G * t) := by
        by_cases h : π / G * t ≤ π / 2
        · exact Real.sin_le_sin_of_le_of_le_pi_div_two (by linarith) h h₁
        rw [← Real.sin_pi_sub (π / G * t)]
        apply Real.sin_le_sin_of_le_of_le_pi_div_two <;> linarith
      change R * Real.sin (π / G) + R * Real.sin (π / G) ≤ 2 * R * Real.sin (π / G * t)
      linarith [mul_le_mul_of_nonneg_left hs hr]

variable {E : Type} [Fintype E]

/-- Incident capacity of a terminal in a loop-free wire multigraph. -/
def incident (u v : E → Option (Fin G)) (b : E → ℝ) (i : Option (Fin G)) :=
  ∑ e, ((if i = u e then b e else 0) + if i = v e then b e else 0)

/-- For one product of wires, each singleton cut must carry the common
payload. Summing those constraints with the feasible prices certifies cost. -/
theorem wire_dual_bound {R b₀ : ℝ} (hG : 3 ≤ G) (hr : 0 ≤ R)
    (u v : E → Option (Fin G)) (b : E → ℝ) (hne : ∀ e, u e ≠ v e)
    (hb : ∀ e, 0 ≤ b e) (cut : ∀ i, b₀ ≤ incident u v b i) :
    R * (1 + (G - 1 : ℝ) * Real.sin (π / G)) * b₀ ≤
      ∑ e, dist (hubSite R (u e)) (hubSite R (v e)) * b e := by
  simp_rw [wire_length hr]
  have hp (i : Option (Fin G)) : 0 ≤ price G R i := by
    obtain ⟨h₀, hπ⟩ := rim_angle hG
    cases i with
    | none => exact mul_nonneg hr (sub_nonneg.mpr (Real.sin_le_one _))
    | some j => exact mul_nonneg hr (Real.sin_nonneg_of_nonneg_of_le_pi h₀ (by linarith))
  calc
    _ = ∑ i, price G R i * b₀ := by
      simp [Fintype.sum_option, price]
      ring
    _ ≤ ∑ i, price G R i * incident u v b i :=
      Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (cut i) (hp i)
    _ = ∑ e, (price G R (u e) + price G R (v e)) * b e := by
      simp only [incident, Finset.mul_sum]
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro e _
      simp only [mul_add, mul_ite, mul_zero, Finset.sum_add_distrib,
        Finset.sum_ite_eq', Finset.mem_univ, ite_true, add_mul]
    _ ≤ _ := Finset.sum_le_sum fun e _ =>
      mul_le_mul_of_nonneg_right (wire_dual_feasible hG hr _ _ (hne e)) (hb e)

/-- Certified intervals per unit radius and payload for twelve terminals
around one hub. The last expression is a spoke plus eleven rim edges. -/
theorem qfn_hub_gap :
    let s := Real.sin (π / 12)
    3.1058285 < 12 * s ∧ 12 * s < 3.1058286 ∧
    3.8470094 < 1 + 11 * s ∧ 1 + 11 * s < 3.8470095 ∧
    6.6940189 < 1 + 22 * s ∧ 1 + 22 * s < 6.6940190 ∧
    12 * s < 1 + 11 * s := by
  intro s
  have h := Real.cos_two_mul_eq_one_sub (π / 12)
  rw [show 2 * (π / 12) = π / 6 by ring, Real.cos_pi_div_six] at h
  have hs : 0 ≤ s := Real.sin_nonneg_of_nonneg_of_le_pi (by positivity) (by linarith [Real.pi_pos])
  have h₃ := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 3)
  have hl : 1.73205080756 < √3 := by nlinarith [Real.sqrt_nonneg 3]
  have hu : √3 < 1.73205080758 := by nlinarith
  have hlo : 0.25881904509 < s := by nlinarith
  have hhi : s < 0.25881904511 := by nlinarith
  exact ⟨by linarith, by linarith, by linarith, by linarith, by linarith, by linarith, by linarith⟩

end

end MLResearch.GQAPlacedTensorsAndSharedLabels
