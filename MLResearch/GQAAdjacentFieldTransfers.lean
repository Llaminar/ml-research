/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import Mathlib.Analysis.Complex.Basic
import Mathlib.Analysis.Complex.Polynomial.Basic
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Series
import Mathlib.LinearAlgebra.Eigenspace.Triangularizable
import Mathlib.LinearAlgebra.Matrix.Gershgorin
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Tactic
import MLResearch.GDNContractiveQuantAndDecay
import MLResearch.QSAMoonshotHadamardQuant

/-!
# Adjacent-field transfers for long-context grouped-query attention

The sibling intervals in the causal decomposition give a discrete Whitney construction
motivated by OpenAI math result 082. The axis and signed-orbit rules use the spherical
quadrature viewpoint of PaperLib's SphericalDesign and result 090. Their exponential
features give deterministic, strictly positive attention masses.

Result 374 motivates comparing key blocks by transport cost. The finite coupling
inequalities here allow a block to place mass at several distant modes. The E₈ bounds
use explicit parity repairs and deep holes, drawing on the lattice geometry of
SpherePacking in OpenAI's ten proofs and Anthropic's lattices project.

The orthogonal residual estimate is the RSS step used in HOSVD. The remaining finite
comparisons concern the Hilbert-space invariant-subspace problem, Rudin–Shapiro signs
(result 076), permutation shuffles (238), and noiseless needle channels (229).
-/

open Finset

namespace MLResearch.GQAAdjacentFieldTransfers
noncomputable section

/-- Real coordinate vectors of dimension `d`. -/
abbrev V (d : ℕ) := Fin d → ℝ

/-- The real Euclidean space with coordinates indexed by `Fin d`. -/
abbrev E (d : ℕ) := EuclideanSpace ℝ (Fin d)

/-- Real square matrices of size `χ`. -/
abbrev Mx (χ : ℕ) := Matrix (Fin χ) (Fin χ) ℝ

/-- The sum of the coordinatewise products of `x` and `y`. -/
def dot {d : ℕ} (x y : V d) := ∑ i, x i * y i

/-- The squared Euclidean length of `x`. -/
def sq {d : ℕ} (x : V d) := dot x x

/-! ## Dyadic rectangles below the causal diagonal -/

/-- The number of dyadic sibling pairs at scale `s < L` among `2 ^ L` indices. -/
def halfN (L s : ℕ) := 2 ^ (L - 1 - s)

/-- The left interval of length `2 ^ s` in dyadic sibling pair `b`. -/
def leftI (s b : ℕ) := Finset.Ico (2 * b * 2 ^ s) ((2 * b + 1) * 2 ^ s)

/-- The right interval of length `2 ^ s` in dyadic sibling pair `b`. -/
def rightI (s b : ℕ) := Finset.Ico ((2 * b + 1) * 2 ^ s) ((2 * b + 2) * 2 ^ s)

/-- The pair `(i, j)` lies in the right and left siblings, respectively, indexed by `p`. -/
def Tile (L i j : ℕ) (p : ℕ × ℕ) : Prop :=
  p.1 < L ∧ p.2 < halfN L p.1 ∧ i ∈ rightI p.1 p.2 ∧ j ∈ leftI p.1 p.2

private theorem tile_succ (L i j s b : ℕ) :
    Tile (L + 1) i j (s + 1, b) ↔ Tile L (i / 2) (j / 2) (s, b) := by
  simp only [Tile, halfN, leftI, rightI, mem_Ico, Nat.succ_lt_succ_iff, pow_succ,
    ← Nat.mul_assoc]
  have he : L + 1 - 1 - (s + 1) = L - 1 - s := by omega
  rw [he]
  omega

private theorem tile_zero (L i j b : ℕ) :
    Tile (L + 1) i j (0, b) ↔ b < 2 ^ L ∧ i = 2 * b + 1 ∧ j = 2 * b := by
  simp [Tile, halfN, leftI, rightI]

private theorem tile_bounds {L i j s b : ℕ} (h : Tile L i j (s, b)) : j < i ∧ i < 2 ^ L := by
  obtain ⟨hs, hb, hm, hn⟩ := h
  have he : L - 1 - s + (s + 1) = L := by omega
  change b < halfN L s at hb
  have hbound := Nat.mul_le_mul_right (2 ^ s) (show 2 * b + 2 ≤ 2 * halfN L s by omega)
  have hw : 2 * halfN L s * 2 ^ s = 2 ^ L := by
    unfold halfN
    rw [Nat.mul_comm 2, Nat.mul_assoc, Nat.mul_comm 2, ← pow_succ, ← pow_add, he]
  rw [hw] at hbound
  exact ⟨lt_of_lt_of_le (mem_Ico.mp hn).2 (mem_Ico.mp hm).1,
    lt_of_lt_of_le (mem_Ico.mp hm).2 hbound⟩

/-- Every strictly causal index pair belongs to the sibling rectangle at its unique separating
scale. -/
theorem whitney_unique : ∀ L i j : ℕ, (j < i ∧ i < 2 ^ L) ↔ ∃! p, Tile L i j p := by
  intro L
  induction L with
  | zero => simp [Tile]; omega
  | succ L ih =>
    intro i j
    constructor
    · rintro ⟨hji, hi⟩
      rw [pow_succ] at hi
      by_cases h : j / 2 = i / 2
      · refine ⟨(0, i / 2), (tile_zero ..).2 ⟨by omega, by omega, by omega⟩, ?_⟩
        rintro ⟨_ | s, b⟩ hp
        · obtain ⟨_, h', _⟩ := (tile_zero ..).1 hp
          congr 1
          omega
        · have := (tile_bounds ((tile_succ ..).1 hp)).1
          omega
      · obtain ⟨⟨s, b⟩, hp, hu⟩ := (ih (i / 2) (j / 2)).1 ⟨by omega, by omega⟩
        refine ⟨(s + 1, b), (tile_succ ..).2 hp, ?_⟩
        rintro ⟨_ | t, c⟩ hc
        · obtain ⟨_, h', h''⟩ := (tile_zero ..).1 hc
          omega
        · exact congrArg (fun p : ℕ × ℕ => (p.1 + 1, p.2)) (hu (t, c) ((tile_succ ..).1 hc))
    · rintro ⟨⟨s, b⟩, hp, _⟩
      exact tile_bounds hp

/-- At scale `s` each unmasked rectangle has two sides of length `2^s`. -/
theorem whitney_scale_card : ∀ L s : ℕ, s < L →
  (Finset.range (halfN L s)).card = 2 ^ (L - 1 - s) ∧
  ∀ b < halfN L s, (rightI s b).card = 2 ^ s ∧ (leftI s b).card = 2 ^ s ∧
    ∀ i ∈ rightI s b, ∀ j ∈ leftI s b, j < i := by
  intro L s _
  refine ⟨by simp [halfN], fun b _ => ⟨?_, ?_, ?_⟩⟩
  · simp [rightI, Nat.add_mul]
    omega
  · simp [leftI, Nat.add_mul]
  · intro i hi j hj
    exact lt_of_lt_of_le (mem_Ico.mp hj).2 (mem_Ico.mp hi).1

/-- Counting rectangles and summing their areas recovers the block count and the full causal pair
count. -/
theorem whitney_conservation : ∀ L : ℕ,
  (∑ s ∈ range L, halfN L s) = 2 ^ L - 1 ∧
  (∑ s ∈ range L, halfN L s * (2 ^ s) ^ 2) = Nat.choose (2 ^ L) 2 := by
  intro L
  have counts : (∑ s ∈ range L, halfN L s) + 1 = 2 ^ L ∧
      2 * (∑ s ∈ range L, halfN L s * (2 ^ s) ^ 2) + 2 ^ L = (2 ^ L) ^ 2 := by
    induction L with
    | zero => simp
    | succ L ih =>
      have shift (s : ℕ) : halfN (L + 1) (s + 1) = halfN L s := by
        unfold halfN
        congr 1
        omega
      rw [sum_range_succ', sum_range_succ']
      simp only [shift, show halfN (L + 1) 0 = 2 ^ L by simp [halfN], pow_zero, one_pow, mul_one]
      have scale (s : ℕ) : halfN L s * (2 ^ (s + 1)) ^ 2 = (halfN L s * (2 ^ s) ^ 2) * 4 := by
        rw [pow_succ]; ring
      simp_rw [scale]
      rw [← sum_mul, pow_succ]
      constructor <;> nlinarith [ih.1, ih.2]
  refine ⟨by omega, ?_⟩
  rw [Nat.choose_two_right]
  have hp : 0 < 2 ^ L := by positivity
  have eq : 2 ^ L * (2 ^ L - 1) + 2 ^ L = (2 ^ L) ^ 2 := by
    rw [← Nat.mul_succ, show ((2 : ℕ) ^ L - 1).succ = 2 ^ L by omega, pow_two]
  omega

/-- A separated block contracts its key and value factors before multiplication by the query
factors. -/
theorem whitney_contract : ∀ (m n r : ℕ) (F : Fin m → V r)
    (G : Fin n → V r) (v : V n) (i : Fin m),
  (∑ j, dot (F i) (G j) * v j) = ∑ a, F i a * ∑ j, G j a * v j := by
  intro m n r F G v i
  simp only [dot, Finset.sum_mul, Finset.mul_sum, mul_assoc]
  exact Finset.sum_comm

/-- Total contraction work over dyadic sibling pairs with rank `r s` at scale `s`. -/
def work (L : ℕ) (r : ℕ → ℝ) := ∑ s ∈ range L, (halfN L s : ℝ) * (2 * 2 ^ s) * r s

/-- For `N = 2^L`, each scale costs `N` times its rank. Geometric rank decay makes the sum linear.
-/
theorem whitney_work : ∀ (L : ℕ) (r : ℕ → ℝ) (R θ : ℝ),
  work L r = 2 ^ L * ∑ s ∈ range L, r s ∧
  ((∀ s < L, r s ≤ R) → work L r ≤ 2 ^ L * L * R) ∧
  (0 ≤ R → 0 ≤ θ → θ < 1 → (∀ s < L, r s ≤ R * θ ^ s) → work L r ≤ 2 ^ L * R / (1 - θ)) := by
  intro L r R θ
  have sz : ∀ s ∈ range L, (halfN L s : ℝ) * (2 * 2 ^ s) = 2 ^ L := by
    intro s hs
    have he : L - 1 - s + (s + 1) = L := by
      have := Finset.mem_range.mp hs
      omega
    unfold halfN
    push_cast
    rw [mul_comm (2 : ℝ) (2 ^ s), ← pow_succ, ← pow_add, he]
  have hw : work L r = 2 ^ L * ∑ s ∈ range L, r s := by
    unfold work
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl (fun s hs => by rw [sz s hs])
  refine ⟨hw, ?_, ?_⟩
  · intro hr
    have hh := Finset.sum_le_sum (s := range L) (fun s hs => hr s (Finset.mem_range.mp hs))
    simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at hh
    rw [hw, mul_assoc]
    exact mul_le_mul_of_nonneg_left hh (by positivity)
  · intro hR ht hlt hr
    have hh := Finset.sum_le_sum (s := range L) (fun s hs => hr s (Finset.mem_range.mp hs))
    rw [← Finset.mul_sum] at hh
    have geom : (∑ i ∈ range L, θ ^ i) * (1 - θ) = 1 - θ ^ L := by
      linarith only [geom_sum_mul θ L]
    have hle : (∑ i ∈ range L, θ ^ i) ≤ 1 / (1 - θ) := by
      apply (le_div_iff₀ (by linarith)).2
      rw [geom]
      linarith [pow_nonneg ht L]
    rw [hw]
    calc
      _ ≤ 2 ^ L * (R * (1 / (1 - θ))) :=
        mul_le_mul_of_nonneg_left (hh.trans (mul_le_mul_of_nonneg_left hle hR)) (by positivity)
      _ = _ := by ring

/-! ## Deterministic positive spherical quadrature -/

/-- A quadrature rule given by a list of weights paired with nodes in `V d`. -/
abbrev Rule (d : ℕ) := List (ℝ × V d)

/-- The weighted sum of `f` over the nodes of the quadrature rule `c`. -/
def ruleAvg {d : ℕ} (c : Rule d) (f : V d → ℝ) := (c.map (fun e => e.1 * f e.2)).sum

/-- The rule has nonnegative weights summing to one. -/
def valid {d : ℕ} (c : Rule d) := (∀ e ∈ c, 0 ≤ e.1) ∧ ruleAvg c (fun _ => 1) = 1

/-- Negating all nodes preserves the weighted sum of every test function. -/
def symmetric {d : ℕ} (c : Rule d) := ∀ f : V d → ℝ,
  ruleAvg c (fun w => f (-w)) = ruleAvg c f

/-- The quadrature rule assigning equal weight to each index of the node family `p`. -/
def uniform {α : Type} [Fintype α] {d : ℕ} (p : α → V d) : Rule d :=
  (Finset.univ.toList.map fun i => ((Fintype.card α : ℝ)⁻¹, p i))

/-- The real sign `1` for `true` and `-1` for `false`. -/
def sgn (b : Bool) : ℝ := if b then 1 else -1

/-- The uniform rule on the signed coordinate axes at radius `√d`. -/
def axis (d : ℕ) : Rule d := uniform fun t : Fin d × Bool => fun j =>
  if j = t.1 then sgn t.2 * Real.sqrt d else 0

private def shellShift (d : ℕ) := Real.sqrt (2 / ((d : ℝ) + 2))

private def shellSq {d : ℕ} (i j : Fin d) :=
  if j = i then 1 + ((d : ℝ) - 1) * shellShift d else 1 - shellShift d

private def shellPoint {d : ℕ} (i : Fin d) (b : Fin d → Bool) : V d :=
  fun j => sgn (b j) * Real.sqrt (shellSq i j)

/-- The uniform shell rule over all choices of distinguished coordinate and coordinate signs. -/
def orbit (d : ℕ) : Rule d := uniform fun t : Fin d × (Fin d → Bool) => shellPoint t.1 t.2

/-- The radial lift that adds mass `2 / (d + 2)` at the origin and rescales the weighted nodes. -/
def liftR {d : ℕ} (c : Rule d) : Rule d :=
  (2 / ((d : ℝ) + 2), 0) :: c.map (fun e =>
    ((d : ℝ) / ((d : ℝ) + 2) * e.1, fun j => Real.sqrt (((d : ℝ) + 2) / d) * e.2 j))

/-- The `k`th moment of the dot product with `x` under the rule `c`. -/
def mom {d : ℕ} (c : Rule d) (x : V d) (k : ℕ) := ruleAvg c (fun w => (dot w x) ^ k)

/-- Target moments `1`, `z`, and `3 * a * z ^ 2` at orders zero, two, and four, and zero
elsewhere. -/
def m5 (a z : ℝ) (k : ℕ) := if k = 0 then 1 else if k = 2 then z else if k = 4 then 3 * a * z ^ 2 else 0

/-- All directional moments through degree `t` match the targets specified by `m5`. -/
def exactMom {d : ℕ} (c : Rule d) (t : ℕ) (a : ℝ) :=
  ∀ (x : V d) (k : ℕ), k ≤ t → mom c x k = m5 a (sq x) k

private theorem avg_congr {d : ℕ} (c : Rule d) {f g : V d → ℝ}
    (h : ∀ e ∈ c, f e.2 = g e.2) : ruleAvg c f = ruleAvg c g := by
  unfold ruleAvg
  congr 1
  exact List.map_congr_left fun e he => congrArg (e.1 * ·) (h e he)

private theorem avg_linear {d : ℕ} (c : Rule d) (u v : ℝ) (f g : V d → ℝ) :
    ruleAvg c (fun w => u * f w + v * g w) = u * ruleAvg c f + v * ruleAvg c g := by
  induction c with
  | nil => simp [ruleAvg]
  | cons e c ih =>
    simp only [ruleAvg, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]
    ring

private theorem avg_scale {d : ℕ} (c : Rule d) (u : ℝ) (f : V d → ℝ) :
    ruleAvg c (fun w => u * f w) = u * ruleAvg c f := by
  simpa using avg_linear c u 0 f f

private theorem avg_const {d : ℕ} {c : Rule d} (hc : valid c) (a : ℝ) :
    ruleAvg c (fun _ => a) = a := by
  simpa [hc.2] using avg_scale c a (fun _ => 1)

private theorem avg_mono {d : ℕ} {c : Rule d} (hn : ∀ e ∈ c, 0 ≤ e.1)
    {f g : V d → ℝ} (h : ∀ e ∈ c, f e.2 ≤ g e.2) : ruleAvg c f ≤ ruleAvg c g := by
  induction c with
  | nil => rfl
  | cons e c ih =>
    apply add_le_add (mul_le_mul_of_nonneg_left (h e (by simp)) (hn e (by simp)))
      (ih (fun t ht => hn t (by simp [ht])) (fun t ht => h t (by simp [ht])))

private theorem dot_neg {d : ℕ} (w x : V d) : dot (-w) x = -dot w x := by
  simp [dot, sum_neg_distrib]

private theorem odd_mom {d : ℕ} {c : Rule d} (hs : symmetric c) (x : V d) {k : ℕ}
    (hk : Odd k) : mom c x k = 0 := by
  have h := hs (fun w => (dot w x) ^ k)
  simp only [dot_neg, hk.neg_pow] at h
  have e := avg_scale c (-1) (fun w => (dot w x) ^ k)
  simp only [neg_one_mul] at e
  unfold mom
  linarith

private theorem uniform_avg {α : Type} [Fintype α] {d : ℕ} (p : α → V d) (f : V d → ℝ) :
    ruleAvg (uniform p) f = (Fintype.card α : ℝ)⁻¹ * ∑ i, f (p i) := by
  classical
  simp [ruleAvg, uniform, List.map_map, Function.comp_def, mul_sum]

private theorem uniform_valid {α : Type} [Fintype α] [Nonempty α] {d : ℕ} (p : α → V d) :
    valid (uniform p) := by
  refine ⟨?_, ?_⟩
  · intro e he
    obtain ⟨i, _, rfl⟩ := List.mem_map.mp he
    positivity
  · simp [uniform_avg, Fintype.card_ne_zero]

private theorem axis_eval {d : ℕ} (f : V d → ℝ) :
    ruleAvg (axis d) f = ((d : ℝ) * 2)⁻¹ * ∑ i : Fin d,
      (f (fun j => if j = i then Real.sqrt d else 0) +
       f (fun j => if j = i then -Real.sqrt d else 0)) := by
  simp [axis, uniform_avg, Fintype.sum_prod_type, sgn]

/-- The antipodal axis rule integrates all directional moments through degree three. -/
theorem axis_three : ∀ d : ℕ, 0 < d → valid (axis d) ∧ symmetric (axis d) ∧ exactMom (axis d) 3 1 := by
  intro d hd
  have : Nonempty (Fin d) := ⟨⟨0, hd⟩⟩
  have hd' : (d : ℝ) ≠ 0 := by positivity
  have hv : valid (axis d) := uniform_valid _
  have hs : symmetric (axis d) := by
    intro f
    simp only [axis_eval]
    congr 1
    apply sum_congr rfl
    intro i _
    have neg_axis (a : ℝ) : -(fun j : Fin d => if j = i then a else 0) =
        (fun j => if j = i then -a else 0) := by funext j; by_cases hj : j = i <;> simp [hj]
    rw [neg_axis, neg_axis, neg_neg, add_comm]
  refine ⟨hv, hs, ?_⟩
  intro x k hk
  interval_cases k
  · simpa [mom, m5] using hv.2
  · exact odd_mom hs x (by decide : Odd 1)
  · simp only [mom, axis_eval, dot, ite_mul, zero_mul, sum_ite_eq', mem_univ, ite_true,
      neg_mul, neg_sq, mul_pow, Real.sq_sqrt (Nat.cast_nonneg d), m5]
    simp only [← two_mul, ← mul_sum, sq, dot, ← pow_two]
    norm_num
    field_simp
  · exact odd_mom hs x (by decide : Odd 3)

private def signedDot {d : ℕ} (a : V d) (b : Fin d → Bool) := ∑ j, sgn (b j) * a j

private theorem sign_second {d : ℕ} (a : V d) :
    (∑ b, signedDot a b ^ 2) = (2 : ℝ) ^ d * ∑ j, a j ^ 2 := by
  induction d with
  | zero => simp [signedDot]
  | succ d ih =>
    rw [← Equiv.sum_comp (Fin.consEquiv (fun _ : Fin (d + 1) => Bool))
      (fun b => signedDot a b ^ 2), Fintype.sum_prod_type_right]
    let t : V d := fun i => a i.succ
    have pair (b : Fin d → Bool) :
        (∑ k, signedDot a (Fin.cons k b) ^ 2) = 2 * (signedDot t b) ^ 2 + 2 * a 0 ^ 2 := by
      simp [signedDot, t, Fin.sum_univ_succ, sgn]
      ring
    change (∑ b, ∑ k, signedDot a (Fin.cons k b) ^ 2) = _
    simp only [pair, sum_add_distrib, ← mul_sum, sum_const, card_univ,
      Fintype.card_fun, Fintype.card_fin, Fintype.card_bool, nsmul_eq_mul, Nat.cast_pow, Nat.cast_ofNat]
    rw [ih t, Fin.sum_univ_succ, pow_succ]
    dsimp [t]
    ring

private theorem orbit_avg {d : ℕ} (f : V d → ℝ) : ruleAvg (orbit d) f =
    ((d : ℝ) * 2 ^ d)⁻¹ * ∑ i, ∑ b, f (shellPoint i b) := by
  simp [orbit, uniform_avg, Fintype.sum_prod_type]

private theorem shell_sum {d : ℕ} (i : Fin d) (q : V d) (u v : ℝ) :
    (∑ j, (if j = i then v else u) * q j) = u * (∑ j, q j) + (v - u) * q i := by
  have split (j : Fin d) : (if j = i then v else u) * q j =
      u * q j + (if j = i then (v - u) * q j else 0) := by split_ifs <;> ring
  simp [split, sum_add_distrib, mul_sum]

/-- The signed orbit averages the distinguished coordinate and the Boolean signs to match
spherical moments through degree five. -/
theorem orbit_five : ∀ d : ℕ, 0 < d → valid (orbit d) ∧ symmetric (orbit d) ∧
  (∀ e ∈ orbit d, sq e.2 = d) ∧ exactMom (orbit d) 5 ((d : ℝ) / (d + 2)) := by
  intro d hd
  have : Nonempty (Fin d) := ⟨⟨0, hd⟩⟩
  have h : 0 < (d : ℝ) := by exact_mod_cast hd
  let s := shellShift d
  let l := 1 - s
  let t := 1 + ((d : ℝ) - 1) * s
  have s2 : s ^ 2 = 2 / ((d : ℝ) + 2) := Real.sq_sqrt (by positivity)
  have s0 : 0 ≤ s := Real.sqrt_nonneg _
  have s1 : s ≤ 1 := by
    have hs : 2 / ((d : ℝ) + 2) ≤ 1 := (div_le_iff₀ (by positivity)).2 (by linarith)
    nlinarith
  have nn (i j : Fin d) : 0 ≤ shellSq i j := by
    unfold shellSq
    change 0 ≤ if j = i then t else l
    split_ifs
    · dsimp [t]; have : (1 : ℝ) ≤ d := by exact_mod_cast hd
      positivity
    · dsimp [l]; linarith
  have hv : valid (orbit d) := uniform_valid _
  have sym : symmetric (orbit d) := by
    intro f
    rw [orbit_avg, orbit_avg]
    congr 1
    apply sum_congr rfl
    intro i _
    let flip : (Fin d → Bool) ≃ (Fin d → Bool) :=
      ⟨fun b j => !(b j), fun b j => !(b j), fun _ => by simp, fun _ => by simp⟩
    rw [← Equiv.sum_comp flip (fun b => f (shellPoint i b))]
    apply sum_congr rfl
    intro b _
    congr 1
    funext j
    cases hh : b j <;> simp [flip, shellPoint, sgn, hh, Pi.neg_apply]
  have radius (i : Fin d) (b : Fin d → Bool) : sq (shellPoint i b) = d := by
    have entry (j : Fin d) : shellPoint i b j * shellPoint i b j = shellSq i j := by
      cases hb : b j <;> simp [shellPoint, sgn, hb, ← pow_two, Real.sq_sqrt (nn i j)]
    simp only [sq, dot, entry]
    have he := shell_sum i (fun _ => 1) l t
    simp only [mul_one, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at he
    change (∑ j, if j = i then t else l) = _
    rw [he]
    dsimp [l, t]
    ring
  refine ⟨hv, sym, ?_, ?_⟩
  · intro e he
    obtain ⟨⟨i, b⟩, _, rfl⟩ := List.mem_map.mp he
    exact radius i b
  intro x k hk
  let T := ∑ j, x j ^ 2
  let Q := ∑ j, x j ^ 4
  let a (i j : Fin d) := Real.sqrt (shellSq i j) * x j
  have dots (i b) : dot (shellPoint i b) x = signedDot (a i) b := by
    simp [dot, signedDot, shellPoint, a, mul_assoc]
  have S2 (i) : (∑ j, (a i j) ^ 2) = l * T + (t - l) * x i ^ 2 := by
    simpa only [a, mul_pow, Real.sq_sqrt (nn i _)] using
      (show (∑ j, shellSq i j * x j ^ 2) = _ from shell_sum i (fun j => x j ^ 2) l t)
  have S4 (i) : (∑ j, (a i j) ^ 4) = l ^ 2 * Q + (t ^ 2 - l ^ 2) * x i ^ 4 := by
    have entry (j) : (a i j) ^ 4 = (if j = i then t ^ 2 else l ^ 2) * x j ^ 4 := by
      rw [show (a i j) ^ 4 = ((a i j) ^ 2) ^ 2 by ring]
      simp only [a, mul_pow, Real.sq_sqrt (nn i j)]
      unfold shellSq
      split_ifs <;> ring
    simpa only [entry] using (shell_sum i (fun j => x j ^ 4) (l ^ 2) (t ^ 2))
  have all2 : (∑ i, (l * T + (t - l) * x i ^ 2)) = d * (l * T) + (t - l) * T := by
    simp [T, sum_add_distrib, ←mul_sum]
  have all4 : (∑ i, (3 * (l * T + (t - l) * x i ^ 2) ^ 2 - 2 * (l ^ 2 * Q + (t ^ 2 - l ^ 2) * x i ^ 4))) =
      d * (3 * (l * T) ^ 2 - 2 * l ^ 2 * Q) + (6 * l * T * (t - l)) * T + (3 * (t - l) ^ 2 - 2 * (t ^ 2 - l ^ 2)) * Q := by
    have eq (i) : 3 * (l * T + (t - l) * x i ^ 2) ^ 2 - 2 * (l ^ 2 * Q + (t ^ 2 - l ^ 2) * x i ^ 4) =
        (3 * (l * T) ^ 2 - 2 * l ^ 2 * Q) + (6 * l * T * (t - l)) * x i ^ 2 + (3 * (t - l) ^ 2 - 2 * (t ^ 2 - l ^ 2)) * x i ^ 4 := by ring
    simp only [eq, sum_add_distrib, ←mul_sum, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, T, Q]
  have eqT : sq x = T := by simp [sq, dot, T, pow_two]
  interval_cases k
  · simpa [mom, m5] using hv.2
  · exact odd_mom sym x (by decide : Odd 1)
  · simp only [mom, orbit_avg, dots, sign_second, S2, ← mul_sum, all2, eqT]
    norm_num [m5]
    dsimp [l, t]
    field_simp
    ring
  · exact odd_mom sym x (by decide : Odd 3)
  · have fourth (i) : (∑ b, signedDot (a i) b ^ 4) =
        (2 : ℝ) ^ d * (3 * (∑ j, a i j ^ 2) ^ 2 - 2 * ∑ j, a i j ^ 4) :=
      QSAMoonshotHadamardQuant.rademacher_fourth_moment _
    simp only [mom, orbit_avg, dots, fourth, S2, S4, ← mul_sum, all4, eqT]
    norm_num [m5]
    have hs : s ^ 2 * ((d : ℝ) + 2) = 2 := (eq_div_iff (by positivity)).mp s2
    dsimp [l, t]
    field_simp
    linear_combination (d : ℝ) * (((d : ℝ) + 2) * Q - 3 * T ^ 2) * hs
  · exact odd_mom sym x (by decide : Odd 5)

/-- A single sphere of squared radius `d` has a strict fourth radial moment deficit relative to
the Gaussian. -/
theorem single_shell : ∀ (d : ℕ) (c : Rule d), 0 < d → valid c →
  (∀ e ∈ c, sq e.2 = d) → ruleAvg c (fun w => (sq w) ^ 2) = (d : ℝ) ^ 2 ∧
    ruleAvg c (fun w => (sq w) ^ 2) < (d : ℝ) * (d + 2) := by
  intro d c hd hc hs
  have eq := (avg_congr c (f := fun w => (sq w) ^ 2) (g := fun _ => (d : ℝ) ^ 2) fun e he =>
    congrArg (· ^ 2) (hs e he)).trans (avg_const hc _)
  exact ⟨eq, by rw [eq]; nlinarith [show 0 < (d : ℝ) by exact_mod_cast hd]⟩

private theorem radial_avg {d : ℕ} (c : Rule d) (f : V d → ℝ) :
    ruleAvg (liftR c) f = 2 / ((d : ℝ) + 2) * f 0 +
      (d : ℝ) / (d + 2) * ruleAvg c (fun w => f (fun j => Real.sqrt (((d : ℝ) + 2) / d) * w j)) := by
  simp only [liftR, ruleAvg, List.map_cons, List.sum_cons, List.map_map, Function.comp_def]
  congr 1
  induction c with
  | nil => simp
  | cons e c ih => simp only [List.map_cons, List.sum_cons, ih]; ring

/-- Adding a central atom and rescaling the shell gives the Gaussian moments through degree five.
-/
theorem radial_five : ∀ (d : ℕ) (c : Rule d), 0 < d → valid c → symmetric c →
  exactMom c 5 ((d : ℝ) / (d + 2)) → valid (liftR c) ∧ symmetric (liftR c) ∧ exactMom (liftR c) 5 1 := by
  intro d c hd hc hs hm
  have h : 0 < (d : ℝ) := by exact_mod_cast hd
  have hn : (d : ℝ) + 2 ≠ 0 := by positivity
  have hv : valid (liftR c) := by
    constructor
    · intro e he
      rcases List.mem_cons.mp he with rfl | he
      · positivity
      · obtain ⟨t, ht, rfl⟩ := List.mem_map.mp he
        exact mul_nonneg (by positivity) (hc.1 t ht)
    · rw [radial_avg, hc.2]
      field_simp
      ring
  have sym : symmetric (liftR c) := by
    intro f
    rw [radial_avg, radial_avg, neg_zero]
    congr 2
    convert hs (fun w => f (fun j => Real.sqrt (((d : ℝ) + 2) / d) * w j)) using 2
    simp [Pi.neg_def]
  let t := Real.sqrt (((d : ℝ) + 2) / d)
  have t2 : t ^ 2 = ((d : ℝ) + 2) / d := Real.sq_sqrt (by positivity)
  have val (x : V d) (k : ℕ) (hk : k ≠ 0) :
      mom (liftR c) x k = (d : ℝ) / (d + 2) * (t ^ k * mom c x k) := by
    rw [mom, radial_avg]
    simp only [dot, Pi.zero_apply, zero_mul, sum_const_zero, zero_pow hk, mul_zero, zero_add,
      mul_assoc, ← mul_sum, mul_pow, avg_scale, mom, t]
  refine ⟨hv, sym, ?_⟩
  intro x k hk
  interval_cases k
  · simpa [mom, m5] using hv.2
  · exact odd_mom sym x (by decide : Odd 1)
  · rw [val x 2 (by decide), hm x 2 (by decide), t2]
    simp [m5]
    field_simp
  · exact odd_mom sym x (by decide : Odd 3)
  · rw [val x 4 (by decide), hm x 4 (by decide), show t ^ 4 = (t ^ 2) ^ 2 by ring, t2]
    simp [m5]
    field_simp
  · exact odd_mom sym x (by decide : Odd 5)

/-- The even terms of the exponential Taylor series through degree `2 * p`. -/
def evenTaylor (p : ℕ) (z : ℝ) := ∑ j ∈ range (p + 1), z ^ (2 * j) / (Nat.factorial (2 * j) : ℝ)

/-- The exponential Taylor polynomial through degree `p` evaluated at `z`. -/
def expTaylor (p : ℕ) (z : ℝ) := ∑ j ∈ range (p + 1), z ^ j / (Nat.factorial j : ℝ)

private def coshTerm (x : ℝ) (i : ℕ) := x ^ (2 * i) / (Nat.factorial (2 * i) : ℝ)

private theorem cosh_tail (x : ℝ) (p : ℕ) :
    HasSum (fun i => coshTerm x (i + (p + 1))) (Real.cosh x - evenTaylor p x) :=
  (hasSum_nat_add_iff' (p + 1)).2 (Real.hasSum_cosh x)

private theorem coshTerm_nn (x : ℝ) (i : ℕ) : 0 ≤ coshTerm x i := by
  unfold coshTerm
  rw [pow_mul]
  positivity

private theorem cosh_tail_four (x : ℝ) :
    0 ≤ Real.cosh x - 1 - x ^ 2 / 2 ∧ Real.cosh x - 1 - x ^ 2 / 2 ≤ x ^ 4 * Real.cosh x / 24 := by
  have ht := cosh_tail x 1
  have he : evenTaylor 1 x = 1 + x ^ 2 / 2 := by norm_num [evenTaylor, sum_range_succ, Nat.factorial]
  rw [he] at ht
  constructor
  · linarith [ht.nonneg fun i => coshTerm_nn x _]
  · have major (i : ℕ) : coshTerm x (i + 2) ≤ (x ^ 4 / 24) * coshTerm x i := by
      have fac : 24 * (Nat.factorial (2 * i) : ℝ) ≤ Nat.factorial (2 * (i + 2)) := by
        rw [show 2 * (i + 2) = 2 * i + 4 by omega]
        simp only [Nat.factorial_succ, Nat.cast_mul, Nat.cast_succ]
        have base : 0 ≤ (Nat.factorial (2 * i) : ℝ) := by positivity
        push_cast
        nlinarith only [base, mul_nonneg (by positivity : 0 ≤ (i : ℝ)) base,
          mul_nonneg (by positivity : 0 ≤ (i : ℝ) ^ 2) base,
          mul_nonneg (by positivity : 0 ≤ (i : ℝ) ^ 3) base,
          mul_nonneg (by positivity : 0 ≤ (i : ℝ) ^ 4) base]
      unfold coshTerm
      rw [show 2 * (i + 2) = 2 * i + 4 by omega, pow_add]
      apply (div_le_iff₀ (by positivity)).2
      field_simp
      have hpow : 0 ≤ x ^ (2 * i) * x ^ 4 := by rw [pow_mul]; positivity
      rw [show 2 * (i + 2) = 2 * i + 4 by omega] at fac
      nlinarith only [mul_le_mul_of_nonneg_left fac hpow]
    have bound := hasSum_le major ht ((Real.hasSum_cosh x).mul_left (x ^ 4 / 24))
    linarith

/-- The axis exponential average is positive, with a fourth-order bound on its quadratic
remainder. -/
theorem axis_cosh : ∀ (d : ℕ) (a : ℝ) (x : V d), 0 < d →
  let A := (∑ i, (Real.exp (a * x i) + Real.exp (-a * x i))) / (2 * d)
  let D := A - 1 - a ^ 2 * sq x / (2 * d)
  A = (∑ i, Real.cosh (a * x i)) / d ∧ 0 < A ∧ 0 ≤ D ∧
    D ≤ (∑ i, (a * x i) ^ 4 * Real.cosh (a * x i)) / (24 * d) := by
  intro d a x hd
  dsimp only
  have h : 0 < (d : ℝ) := by exact_mod_cast hd
  have : Nonempty (Fin d) := ⟨⟨0, hd⟩⟩
  have eq : (∑ i, (Real.exp (a * x i) + Real.exp (-a * x i))) / (2 * d) =
      (∑ i, Real.cosh (a * x i)) / d := by
    simp only [Real.cosh_eq, neg_mul, ← sum_div]
    ring
  rw [eq]
  let R i := Real.cosh (a * x i) - 1 - (a * x i) ^ 2 / 2
  have err : (∑ i, Real.cosh (a * x i)) / d - 1 - a ^ 2 * sq x / (2 * d) = (∑ i, R i) / d := by
    simp only [R, sum_sub_distrib, ← sum_div, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul,
      mul_one, mul_pow, ← mul_sum, sq, dot, ← pow_two]
    field_simp
  rw [err]
  refine ⟨rfl, div_pos (sum_pos (fun i _ => Real.cosh_pos _) univ_nonempty) h,
    div_nonneg (sum_nonneg fun i _ => (cosh_tail_four _).1) h.le, ?_⟩
  have bound := sum_le_sum (s := univ) fun i _ => (cosh_tail_four (a * x i)).2
  rw [← sum_div] at bound
  calc
    _ ≤ _ := div_le_div_of_nonneg_right bound h.le
    _ = _ := by ring

/-- The Gaussian prefactor `exp (-(sq u + sq k) / 2)` for exponential features. -/
def front {d : ℕ} (u k : V d) := Real.exp (-(sq u + sq k) / 2)

/-- The quadrature approximation to the exponential dot-product kernel at `u` and `k`. -/
def favor {d : ℕ} (c : Rule d) (u k : V d) := front u k * ruleAvg c (fun w => Real.exp (dot w (u + k)))

private theorem positive_avg {d : ℕ} {c : Rule d} (hc : valid c) (f : V d → ℝ)
    (hf : ∀ w, 0 < f w) : 0 < ruleAvg c f := by
  have lower (l : Rule d) : ∃ δ : ℝ, 0 < δ ∧ ∀ e ∈ l, δ ≤ f e.2 := by
    induction l with
    | nil => exact ⟨1, by norm_num, by simp⟩
    | cons e l ih =>
      obtain ⟨δ, hδ, hl⟩ := ih
      exact ⟨min (f e.2) δ, lt_min (hf _) hδ, fun t ht => by
        rcases List.mem_cons.mp ht with rfl | ht
        · exact min_le_left ..
        · exact (min_le_right ..).trans (hl t ht)⟩
  obtain ⟨δ, hδ, h⟩ := lower c
  exact hδ.trans_le ((avg_const hc δ).symm.le.trans (avg_mono hc.1 h))

/-- Every nonempty key sum has positive mass. Matching the truncated moments bounds the kernel
error by the larger of the two Taylor tails. -/
theorem favor_certificate : ∀ (d n p : ℕ) (c : Rule d) (u k : V d) (keys : Fin n → V d) (B : ℝ),
  0 < n → valid c → symmetric c → 0 ≤ B →
  let x := u + k
  let h := sq x / 2
  (∀ e ∈ c, |dot e.2 x| ≤ B) →
  ruleAvg c (fun w => evenTaylor p (dot w x)) = expTaylor p h →
  0 < (∑ i, favor c u (keys i)) ∧ |favor c u k - Real.exp (dot u k)| ≤
  front u k * max (Real.cosh B - evenTaylor p B) (Real.exp h - expTaylor p h) := by
  intro d n p c u k keys B hn hc hs _ x h hb hm
  have hfront : 0 < front u k := Real.exp_pos _
  refine ⟨sum_pos (fun i _ => mul_pos (Real.exp_pos _) (positive_avg hc _ fun _ => Real.exp_pos _))
    ⟨⟨0, hn⟩, mem_univ _⟩, ?_⟩
  have sym : ruleAvg c (fun w => Real.exp (dot w x)) = ruleAvg c (fun w => Real.cosh (dot w x)) := by
    have ha := avg_linear c (1 / 2) (1 / 2) (fun w => Real.exp (dot w x)) (fun w => Real.exp (-dot w x))
    have he := hs (fun w => Real.exp (dot w x))
    simp only [dot_neg] at he
    have hc' := avg_congr c (f := fun w => Real.cosh (dot w x))
      (g := fun w => 1 / 2 * Real.exp (dot w x) + 1 / 2 * Real.exp (-dot w x))
      (fun e _ => by rw [Real.cosh_eq]; ring)
    linarith
  have trueK : Real.exp (dot u k) = front u k * Real.exp h := by
    rw [front, ← Real.exp_add]
    congr 1
    dsimp [h, x, sq, dot]
    simp only [add_mul, mul_add, sum_add_distrib]
    rw [show (∑ i, k i * u i) = ∑ i, u i * k i by simp [mul_comm]]
    ring
  have hnn : 0 ≤ h := by
    exact div_nonneg (sum_nonneg (s := univ) fun i _ => mul_self_nonneg (x i)) (by norm_num)
  have expRem : 0 ≤ Real.exp h - expTaylor p h := by
    have ht := (hasSum_nat_add_iff' (p + 1)).2 (NormedSpace.expSeries_div_hasSum_exp h)
    rw [← Real.exp_eq_exp_ℝ] at ht
    exact ht.nonneg (fun _ => by positivity)
  let R w := Real.cosh (dot w x) - evenTaylor p (dot w x)
  have balance : ruleAvg c R = ruleAvg c (fun w => Real.cosh (dot w x)) - expTaylor p h := by
    rw [← hm]
    simpa [R, sub_eq_add_neg] using
      avg_linear c 1 (-1) (fun w => Real.cosh (dot w x)) (fun w => evenTaylor p (dot w x))
  have lo : 0 ≤ ruleAvg c R := (avg_const hc 0).symm.le.trans
    (avg_mono hc.1 fun e _ => (cosh_tail _ p).nonneg fun i => coshTerm_nn _ _)
  have hi : ruleAvg c R ≤ Real.cosh B - evenTaylor p B := by
    rw [← avg_const hc (Real.cosh B - evenTaylor p B)]
    apply avg_mono hc.1
    intro e he
    apply hasSum_le _ (cosh_tail _ p) (cosh_tail _ p)
    intro i
    unfold coshTerm
    apply div_le_div_of_nonneg_right _ (by positivity)
    rw [← Even.pow_abs (even_two_mul _) (dot e.2 x)]
    exact pow_le_pow_left₀ (abs_nonneg _) (hb e he) _
  change |front u k * ruleAvg c (fun w => Real.exp (dot w x)) - Real.exp (dot u k)| ≤ _
  rw [trueK, sym, ← mul_sub, abs_mul, abs_of_pos hfront]
  apply mul_le_mul_of_nonneg_left _ hfront.le
  exact abs_le.mpr ⟨by linarith [le_max_right (Real.cosh B - evenTaylor p B) (Real.exp h - expTaylor p h)],
    by linarith [le_max_left (Real.cosh B - evenTaylor p B) (Real.exp h - expTaylor p h)]⟩

/-! ## Transport certificates for multimodal blocks -/

/-- The transport plan `G` is nonnegative with row sums `p` and column sums `a`. -/
def coupled {n m : ℕ} (p : V n) (a : V m) (G : Fin n → V m) :=
  (∀ i j, 0 ≤ G i j) ∧ (∀ i, ∑ j, G i j = p i) ∧ (∀ j, ∑ i, G i j = a j)

/-- Total transport cost of plan `G` with pairwise costs `C`. -/
def pcost {n m : ℕ} (G C : Fin n → V m) := ∑ i, ∑ j, G i j * C i j

/-- Every coupling bounds the difference of its marginal averages by the average pointwise cost.
-/
theorem coupling_lipschitz : ∀ (n m : ℕ) (p f : V n) (a g : V m) (G C : Fin n → V m),
  coupled p a G → (∀ i j, |f i - g j| ≤ C i j) → |dot p f - dot a g| ≤ pcost G C := by
  intro n m p f a g G C h hC
  obtain ⟨hn, hr, hc⟩ := h
  have hleft : dot p f = ∑ i, ∑ j, G i j * f i := by
    simp_rw [← Finset.sum_mul, hr]
    rfl
  have hright : dot a g = ∑ i, ∑ j, G i j * g j := by
    rw [Finset.sum_comm]
    simp_rw [← Finset.sum_mul, hc]
    rfl
  rw [hleft, hright, ← Finset.sum_sub_distrib]
  simp_rw [← Finset.sum_sub_distrib, ← mul_sub]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
  rw [abs_mul, abs_of_nonneg (hn i j)]
  exact mul_le_mul_of_nonneg_left (hC i j) (hn i j)

/-- Transport cost of `G` using Euclidean distances between the two point families. -/
def lipCost {n m d : ℕ} (G : Fin n → V m) (x : Fin n → E d) (y : Fin m → E d) :=
  pcost G (fun i j => ‖x i - y j‖)

/-- The unnormalized exponential attention weight of key `x i` for query `u`. -/
def wt {n d : ℕ} (u : E d) (x : Fin n → E d) (i : Fin n) := Real.exp (inner ℝ u (x i))

/-- All query–key inner products in both key families are at most `M`. -/
def both {n m d : ℕ} (M : ℝ) (u : E d) (x : Fin n → E d) (y : Fin m → E d) :=
  (∀ i, inner ℝ u (x i) ≤ M) ∧ (∀ j, inner ℝ u (y j) ≤ M)

private theorem weight_delta {d : ℕ} (u x y : E d) {M : ℝ}
    (hx : inner ℝ u x ≤ M) (hy : inner ℝ u y ≤ M) :
    |Real.exp (inner ℝ u x) - Real.exp (inner ℝ u y)| ≤ Real.exp M * ‖u‖ * ‖x - y‖ := by
  have step {a b : ℝ} (h : a ≤ b) (hb : b ≤ M) :
      Real.exp b - Real.exp a ≤ Real.exp M * (b - a) := by
    have h' := mul_le_mul_of_nonneg_left (Real.add_one_le_exp (a - b)) (Real.exp_pos b).le
    rw [← Real.exp_add, show b + (a - b) = a by ring] at h'
    exact le_trans (by linarith : _ ≤ Real.exp b * (b - a))
      (mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr hb) (sub_nonneg.mpr h))
  have scalar : |Real.exp (inner ℝ u x) - Real.exp (inner ℝ u y)| ≤
      Real.exp M * |inner ℝ u x - inner ℝ u y| := by
    rcases le_total (inner ℝ u x) (inner ℝ u y) with h | h
    · simpa [abs_of_nonpos (sub_nonpos.mpr h),
        abs_of_nonpos (sub_nonpos.mpr (Real.exp_le_exp.mpr h))] using step h hy
    · simpa [abs_of_nonneg (sub_nonneg.mpr h),
        abs_of_nonneg (sub_nonneg.mpr (Real.exp_le_exp.mpr h))] using step h hx
  rw [← inner_sub_right] at scalar
  exact scalar.trans (by rw [mul_assoc]; gcongr; exact abs_real_inner_le_norm u (x - y))

/-- The exponential attention mass is stable under any coupling. Choosing a minimum-cost coupling
gives the finite Wasserstein-1 bound. -/
theorem transport_mass : ∀ (n m d : ℕ) (p : V n) (a : V m) (G : Fin n → V m)
  (u : E d) (x : Fin n → E d) (y : Fin m → E d) (M : ℝ),
  coupled p a G → both M u x y →
  |dot p (wt u x) - dot a (wt u y)| ≤ Real.exp M * ‖u‖ * lipCost G x y := by
  intro n m d p a G u x y M hc hM
  have h := coupling_lipschitz n m p (wt u x) a (wt u y) G _
    hc (fun i j => weight_delta u (x i) (y j) (hM.1 i) (hM.2 j))
  convert h using 1
  simp only [lipCost, pcost, mul_sum]
  apply sum_congr rfl
  intro i _
  apply sum_congr rfl
  intro j _
  ring

/-- The attention numerator formed by summing values with weights `p i * wt u x i`. -/
def num {n d v : ℕ} (p : V n) (u : E d) (x : Fin n → E d) (z : Fin n → E v) :=
  ∑ i, (p i * wt u x i) • z i

/-- The numerator error separates transport of values from transport of keys. -/
theorem transport_value : ∀ (n m d v : ℕ) (p : V n) (a : V m) (G : Fin n → V m)
  (u : E d) (x : Fin n → E d) (y : Fin m → E d) (z : Fin n → E v) (w : Fin m → E v) (M B : ℝ),
  coupled p a G → both M u x y → (∀ j, ‖w j‖ ≤ B) →
  ‖num p u x z - num a u y w‖ ≤ Real.exp M * (lipCost G z w + B * ‖u‖ * lipCost G x y) := by
  intro n m d v p a G u x y z w M B hc hM hB
  let X i := wt u x i • z i
  let Y j := wt u y j • w j
  have eq : num p u x z - num a u y w = ∑ i, ∑ j, G i j • (X i - Y j) := by
    simp_rw [smul_sub, sum_sub_distrib]
    congr 1
    · simp_rw [← sum_smul, hc.2.1, X, smul_smul]
      rfl
    · rw [sum_comm]
      simp_rw [← sum_smul, hc.2.2, Y, smul_smul]
      rfl
  have point (i j) : ‖X i - Y j‖ ≤ Real.exp M *
      (‖z i - w j‖ + B * ‖u‖ * ‖x i - y j‖) := by
    have e : X i - Y j = wt u x i • (z i - w j) + (wt u x i - wt u y j) • w j := by
      simp [X, Y, smul_sub, sub_smul]
    rw [e]
    apply (norm_add_le ..).trans
    rw [norm_smul, norm_smul, Real.norm_eq_abs, abs_of_pos (show 0 < wt u x i from Real.exp_pos _), Real.norm_eq_abs]
    have h1 := mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr (hM.1 i)) (norm_nonneg (z i - w j))
    have h2 := mul_le_mul (weight_delta u (x i) (y j) (hM.1 i) (hM.2 j)) (hB j)
      (norm_nonneg _) (by positivity)
    dsimp [wt] at *
    linarith
  rw [eq]
  calc
    _ ≤ ∑ i, ∑ j, G i j * (Real.exp M * (‖z i - w j‖ + B * ‖u‖ * ‖x i - y j‖)) := by
      apply (norm_sum_le ..).trans
      apply sum_le_sum
      intro i _
      apply (norm_sum_le ..).trans
      apply sum_le_sum
      intro j _
      simpa [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hc.1 i j)] using
        mul_le_mul_of_nonneg_left (point i j) (hc.1 i j)
    _ = _ := by
      simp only [lipCost, pcost, mul_add, sum_add_distrib, mul_sum]
      congr 1 <;> apply sum_congr rfl <;> intro i _ <;> apply sum_congr rfl <;> intro j _ <;> ring

/-- A positive certified lower bound for the true mass propagates both errors to normalized
output. -/
theorem transport_ratio : ∀ (v : ℕ) (A Ah : E v) (Z Zh e f : ℝ),
  |Z - Zh| ≤ e → ‖A - Ah‖ ≤ f → e < Zh →
  ‖Z⁻¹ • A - Zh⁻¹ • Ah‖ ≤ (f + ‖Zh⁻¹ • Ah‖ * e) / (Zh - e) := by
  intro v A Ah Z Zh e f he hf h
  have ⟨hl, hu⟩ := abs_le.mp he
  have hz : 0 < Z := by linarith
  have hzh : 0 < Zh := by linarith [abs_nonneg (Z - Zh)]
  let y := Zh⁻¹ • Ah
  have hy : Zh • y = Ah := by simp [y, smul_smul, hzh.ne']
  have eq : Z • (Z⁻¹ • A - y) = A - Ah + (Zh - Z) • y := by
    rw [smul_sub, smul_smul, mul_inv_cancel₀ hz.ne', one_smul, sub_smul, hy]
    abel
  apply (le_div_iff₀ (sub_pos.mpr h)).2
  calc
    _ ≤ ‖Z⁻¹ • A - y‖ * Z := mul_le_mul_of_nonneg_left (by linarith) (norm_nonneg _)
    _ = ‖Z • (Z⁻¹ • A - y)‖ := by rw [norm_smul, Real.norm_eq_abs, abs_of_pos hz, mul_comm]
    _ ≤ _ := by
      rw [eq]
      apply (norm_add_le ..).trans
      rw [norm_smul, Real.norm_eq_abs, abs_sub_comm, mul_comm]
      exact add_le_add hf (mul_le_mul_of_nonneg_left he (norm_nonneg y))

/-- Collapsing repeated atoms onto their modes preserves every weighted observable exactly. -/
theorem atomic_modes : ∀ (n m : ℕ) (s : Fin n → Fin m) (p : V n) (f : V m),
  (∑ i, p i * f (s i)) = ∑ j, (∑ i ∈ univ.filter (fun i => s i = j), p i) * f j := by
  intro n m s p f
  classical
  simp_rw [Finset.sum_mul, Finset.sum_filter]
  rw [Finset.sum_comm]
  simp

/-! ## Parity repair and equal-covolume lattice covers -/

/-- Membership in the eight-dimensional integer lattice. -/
def Z8 (y : V 8) := ∃ z : Fin 8 → ℤ, ∀ i, y i = (z i : ℝ)

/-- Membership in the lattice of integer eight-vectors with even coordinate sum. -/
def D8 (y : V 8) := ∃ z : Fin 8 → ℤ, Even (∑ i, z i) ∧ ∀ i, y i = (z i : ℝ)

/-- Membership in the union of `D8` and its translate by the all-halves vector. -/
def E8 (y : V 8) := D8 y ∨ D8 (fun i => y i - 1 / 2)

/-- Every point has squared distance at most `r` from some point of `S`. -/
def coversSq (S : V 8 → Prop) (r : ℝ) := ∀ x : V 8, ∃ y, S y ∧ sq (x - y) ≤ r

/-- Some point has squared distance at least `r` from every point of `S`. -/
def deepSq (S : V 8 → Prop) (r : ℝ) := ∃ x : V 8, ∀ y, S y → r ≤ sq (x - y)

/-- A matrix whose rows form a lattice basis for `E8`. -/
def gen8 : Matrix (Fin 8) (Fin 8) ℝ := fun i j =>
  if i.val = 0 then 1 / 2 else if i.val = 7 then (if 6 ≤ j.val then 1 else 0)
  else (if j.val = i.val then 1 else if j.val = i.val + 1 then -1 else 0)

private theorem e8_parity_bound (t : V 8) (a b : ℝ)
    (ha : 0 ≤ a) (hb : 0 ≤ b)
    (ht : ∀ i, 0 ≤ t i ∧ t i ≤ a)
    (hs : ∀ i, 0 ≤ 1 / 2 - t i ∧ 1 / 2 - t i ≤ b) :
    min ((∑ i, t i ^ 2) + 1 - 2 * a) ((∑ i, (1 / 2 - t i) ^ 2) + 1 - 2 * b) ≤ 1 := by
  by_cases h : (∑ i, t i) ≤ 2
  · apply min_le_of_left_le
    have hh : (∑ i, t i ^ 2) ≤ a * ∑ i, t i := by
      rw [Finset.mul_sum]
      exact Finset.sum_le_sum fun i _ => by
        rw [pow_two]
        exact mul_le_mul_of_nonneg_right (ht i).2 (ht i).1
    linarith [mul_le_mul_of_nonneg_left h ha]
  · apply min_le_of_right_le
    have hsum : (∑ i, (1 / 2 - t i)) ≤ 2 := by
      rw [Finset.sum_sub_distrib]
      norm_num
      linarith
    have hh : (∑ i, (1 / 2 - t i) ^ 2) ≤ b * ∑ i, (1 / 2 - t i) := by
      rw [Finset.mul_sum]
      exact Finset.sum_le_sum fun i _ => by
        rw [pow_two]
        exact mul_le_mul_of_nonneg_right (hs i).2 (hs i).1
    linarith [mul_le_mul_of_nonneg_left hsum hb]

private theorem parity_repair (x : V 8) (z : Fin 8 → ℤ) (a : Fin 8)
    (ha : |x a - z a| ≤ 1 / 2) :
    ∃ v : Fin 8 → ℤ, Even (∑ i, v i) ∧
      (∑ i, (x i - v i) ^ 2) ≤ (∑ i, |x i - z i| ^ 2) + 1 - 2 * |x a - z a| := by
  by_cases even : Even (∑ i, z i)
  · exact ⟨z, even, by simp only [sq_abs]; linarith⟩
  let u : ℤ := if (z a : ℝ) ≤ x a then 1 else -1
  let v i := z i + if i = a then u else 0
  have es : ∑ i, v i = (∑ i, z i) + u := by simp [v, sum_add_distrib]
  refine ⟨v, ?_, ?_⟩
  · rw [es, Int.even_iff]
    rw [Int.even_iff] at even
    dsimp [u]
    split_ifs <;> omega
  · have eq (i) : (x i - v i) ^ 2 = |x i - z i| ^ 2+
        (if i = a then 1 - 2 * |x a - z a| else 0) := by
      by_cases hi : i = a
      · subst i
        simp only [v, u, ite_true]
        split_ifs with hh <;> push_cast <;>
          first | rw [abs_of_nonneg (by linarith : 0 ≤ x a - z a)]; ring
                | rw [abs_of_nonpos (by linarith : x a - z a ≤ 0)]; ring
      · simp [v, hi]
    simp [eq, sum_add_distrib]
    linarith

/-- Every point is within squared distance one of one of the two parity-corrected cosets. -/
theorem e8_cover : coversSq E8 1 := by
  intro x
  let z i := round (x i)
  let t i := |x i - z i|
  let w i := if (z i : ℝ) ≤ x i then z i else z i - 1
  let y i := x i - 1 / 2
  have ht (i) : t i ≤ 1 / 2 := abs_sub_round _
  have hw (i) : |y i - w i| = 1 / 2 - t i := by
    have hh := ht i
    dsimp [t] at hh
    dsimp [y, w, t]
    split_ifs with h
    · rw [abs_of_nonneg (sub_nonneg.mpr h)] at hh ⊢
      rw [abs_of_nonpos (by linarith : x i - 1 / 2 - z i ≤ 0)]
      ring
    · push_cast
      rw [abs_of_nonpos (by linarith : x i - z i ≤ 0)] at hh ⊢
      rw [abs_of_nonneg (by linarith : 0 ≤ x i - 1 / 2 - (z i - 1))]
      ring
  obtain ⟨a, _, ha⟩ := exists_max_image univ t univ_nonempty
  obtain ⟨b, _, hb⟩ := exists_max_image univ (fun i => 1 / 2 - t i) univ_nonempty
  have cut := e8_parity_bound t (t a) (1 / 2 - t b) (abs_nonneg _) (by linarith [ht b])
    (fun i => ⟨abs_nonneg _, ha i (mem_univ i)⟩) (fun i => ⟨by linarith [ht i], hb i (mem_univ i)⟩)
  rcases min_le_iff.mp cut with left | right
  · obtain ⟨v, hv, hd⟩ := parity_repair x z a (ht a)
    refine ⟨fun i => (v i : ℝ), Or.inl ⟨v, hv, fun _ => rfl⟩, ?_⟩
    simpa [sq, dot, pow_two] using hd.trans left
  · obtain ⟨v, hv, hd⟩ := parity_repair y w b (by rw [hw]; linarith [show 0 ≤ t b from abs_nonneg _])
    simp only [hw] at hd
    refine ⟨fun i => (v i : ℝ) + 1 / 2, Or.inr ⟨v, hv, fun i => by ring⟩, ?_⟩
    have eq (i) : x i - ((v i : ℝ) + 1 / 2) = y i - v i := by dsimp [y]; ring
    simpa only [sq, dot, Pi.sub_apply, eq, ← pow_two] using hd.trans right

private theorem strip_column {n : ℕ} (A : Mx (n + 1)) (h : ∀ i : Fin n, A i.succ 0 = 0) :
    A.det = A 0 0 * (A.submatrix Fin.succ Fin.succ).det := by
  rw [Matrix.det_succ_column_zero, Fin.sum_univ_succ]
  simp [h]

private theorem gen_det : |gen8.det| = 1 := by
  let B7 : Mx 7 := gen8.submatrix Fin.succ Fin.succ
  let B6 : Mx 6 := B7.submatrix Fin.succ Fin.succ
  let B5 : Mx 5 := B6.submatrix Fin.succ Fin.succ
  let B4 : Mx 4 := B5.submatrix Fin.succ Fin.succ
  let B3 : Mx 3 := B4.submatrix Fin.succ Fin.succ
  let B2 : Mx 2 := B3.submatrix Fin.succ Fin.succ
  have h8 : gen8.det = (1 / 2 : ℝ) * B7.det := by
    rw [strip_column _ (by intro i; fin_cases i <;> rfl)]
    rfl
  have h7 : B7.det = B6.det := by
    rw [strip_column _ (by intro i; fin_cases i <;> rfl)]
    change 1 * B6.det = _
    rw [one_mul]
  have h6 : B6.det = B5.det := by
    rw [strip_column _ (by intro i; fin_cases i <;> rfl)]
    change 1 * B5.det = _
    rw [one_mul]
  have h5 : B5.det = B4.det := by
    rw [strip_column _ (by intro i; fin_cases i <;> rfl)]
    change 1 * B4.det = _
    rw [one_mul]
  have h4 : B4.det = B3.det := by
    rw [strip_column _ (by intro i; fin_cases i <;> rfl)]
    change 1 * B3.det = _
    rw [one_mul]
  have h3 : B3.det = B2.det := by
    rw [strip_column _ (by intro i; fin_cases i <;> rfl)]
    change 1 * B2.det = _
    rw [one_mul]
  rw [h8, h7, h6, h5, h4, h3, Matrix.det_fin_two]
  norm_num [B2, B3, B4, B5, B6, B7, Matrix.submatrix, gen8]

private def offsets (z : Fin 8 → ℤ) : Fin 8 → ℤ :=
  ![0, z 1, z 2 - z 1, z 3 - z 2, z 4 - z 3, z 5 - z 4, z 6 - z 5 + z 7, z 7 - z 6]

private theorem basis_eval (z : Fin 8 → ℤ) (j : Fin 8) :
    (∑ i, (z i : ℝ) * gen8 i j) = (z 0 : ℝ) / 2 + offsets z j := by
  fin_cases j <;> norm_num [Fin.sum_univ_succ, gen8, offsets] <;> ring

private theorem gen_span (y : V 8) :
    E8 y ↔ ∃ z : Fin 8 → ℤ, ∀ j, y j = ∑ i, (z i : ℝ) * gen8 i j := by
  constructor
  · have encode (v : Fin 8 → ℤ) (hv : Even (∑ i, v i)) (q : ℤ)
        (hy : ∀ j, y j = v j + (q : ℝ) / 2) : ∃ z : Fin 8 → ℤ,
          ∀ j, y j = ∑ i, (z i : ℝ) * gen8 i j := by
      obtain ⟨m, hm⟩ := hv
      let a i := v i - v 0
      let z : Fin 8 → ℤ := ![2 * v 0 + q, a 1, a 1 + a 2, a 1 + a 2 + a 3,
        a 1 + a 2 + a 3 + a 4, a 1 + a 2 + a 3 + a 4 + a 5, m - 4 * v 0 - a 7, m - 4 * v 0]
      have hoff (j) : offsets z j = v j - v 0 := by
        simp [Fin.sum_univ_succ] at hm
        fin_cases j <;> norm_num [offsets, z, a]
        omega
      refine ⟨z, fun j => ?_⟩
      rw [basis_eval, hoff, hy]
      change _ = ((2 * v 0 + q : ℤ) : ℝ) / 2 + ((v j - v 0 : ℤ) : ℝ)
      push_cast
      ring
    rintro (⟨v, hv, hy⟩ | ⟨v, hv, hy⟩)
    · exact encode v hv 0 fun j => by simp [hy]
    · exact encode v hv 1 fun j => by have hh := hy j; dsimp at hh; push_cast; linarith
  · rintro ⟨z, hz⟩
    let b := z 0 / 2
    let v i := b + offsets z i
    have hv : Even (∑ i, v i) := by
      refine ⟨4 * b + z 7, ?_⟩
      norm_num [v, offsets, Fin.sum_univ_succ]
      ring
    have hz' (j) := (hz j).trans (basis_eval z j)
    have h : z 0 = 2 * b ∨ z 0 = 2 * b + 1 := by dsimp [b]; omega
    rcases h with he | ho
    · left
      refine ⟨v, hv, fun j => ?_⟩
      rw [hz', he]
      dsimp [v]
      push_cast
      ring
    · right
      refine ⟨v, hv, fun j => ?_⟩
      dsimp only
      rw [hz', ho]
      dsimp [v]
      push_cast
      ring

private theorem half_far (z : ℤ) : (1 / 4 : ℝ) ≤ (1 / 2 - (z : ℝ)) ^ 2 := by
  rcases le_or_gt z 0 with h | h
  · have hz : (z : ℝ) ≤ 0 := by exact_mod_cast h
    nlinarith [sq_nonneg (z : ℝ)]
  · have hz : 1 ≤ (z : ℝ) := by exact_mod_cast (show 1 ≤ z by omega)
    nlinarith [mul_nonneg (by linarith : 0 ≤ (z : ℝ)) (sub_nonneg.mpr hz)]

/-- Deep holes attain both radii, and the displayed determinant-one basis generates the entire E₈
lattice. -/
theorem lattice_holes_rate : deepSq E8 1 ∧ coversSq Z8 2 ∧ deepSq Z8 2 ∧
  |gen8.det| = 1 ∧ ∀ y, E8 y ↔ ∃ z : Fin 8 → ℤ, ∀ j, y j = ∑ i, (z i : ℝ) * gen8 i j := by
  have sumSq (x y : V 8) : sq (x - y) = ∑ i, (x i - y i) ^ 2 := by simp [sq, dot, pow_two]
  refine ⟨?_, ?_, ?_, gen_det, gen_span⟩
  · let v : Fin 8 → ℤ := fun i => if i = 0 then 1 else 0
    refine ⟨fun i => (v i : ℝ), ?_⟩
    intro y hy
    rw [sumSq]
    rcases hy with ⟨z, hz, hy⟩ | ⟨z, _, hy⟩
    · have hn : ∃ i, v i ≠ z i := by
        by_contra! he
        have eq : v = z := funext he
        rw [← eq] at hz
        simp [v] at hz
      obtain ⟨i, hi⟩ := hn
      have hh : (1 : ℤ) ≤ (v i - z i) ^ 2 := by
        have := sq_pos_of_ne_zero (sub_ne_zero.mpr hi)
        omega
      have hr : (1 : ℝ) ≤ ((v i : ℝ) - (z i : ℝ)) ^ 2 := by exact_mod_cast hh
      simp only [hy]
      exact hr.trans (single_le_sum (fun j _ => sq_nonneg ((v j : ℝ) - z j)) (mem_univ i))
    · have lower (i) : (1 / 4 : ℝ) ≤ ((v i : ℝ) - y i) ^ 2 := by
        have hh := hy i
        change y i - 1 / 2 = (z i : ℝ) at hh
        have eq : ((v i : ℝ) - y i) ^ 2 = (1 / 2 - ((v i - z i : ℤ) : ℝ)) ^ 2 := by
          push_cast
          rw [show y i = z i + 1 / 2 by linarith]
          ring
        rw [eq]
        exact half_far _
      have h := sum_le_sum (s := univ) fun i _ => lower i
      norm_num at h
      linarith
  · intro x
    refine ⟨fun i => (round (x i) : ℝ), ⟨fun i => round (x i), fun _ => rfl⟩, ?_⟩
    rw [sumSq]
    have h := sum_le_sum (s := univ) fun i _ =>
      (sq_le_sq' (abs_le.mp (abs_sub_round (x i))).1 (abs_le.mp (abs_sub_round (x i))).2)
    norm_num at h
    exact h
  · refine ⟨fun _ => 1 / 2, ?_⟩
    rintro y ⟨z, hz⟩
    rw [sumSq]
    have h := sum_le_sum (s := univ) fun i _ => half_far (z i)
    norm_num at h
    simpa only [hz] using h

/-- At every positive scale, the cubic covering radius gives more than twice the E₈ secant excess.
-/
theorem secant_cover : ∀ x : ℝ, 0 < x →
  2 * (Real.cosh x - 1) < Real.cosh (Real.sqrt 2 * x) - 1 := by
  intro x hx
  have series (z : ℝ) : HasSum (fun i => coshTerm z (i + 1)) (Real.cosh z - 1) := by
    simpa [evenTaylor] using cosh_tail z 0
  have eq (i : ℕ) : coshTerm (Real.sqrt 2 * x) (i + 1) =
      (2 : ℝ) ^ (i + 1) * coshTerm x (i + 1) := by
    simp [coshTerm, mul_pow, pow_mul, Real.sq_sqrt, mul_div_assoc]
  apply hasSum_lt (i := 1) _ _ ((series x).mul_left 2) (series _)
  · intro i
    change 2 * coshTerm x (i + 1) ≤ coshTerm _ (i + 1)
    rw [eq]
    exact mul_le_mul_of_nonneg_right (by rw [pow_succ]; linarith [one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 2) (n := i)])
      (coshTerm_nn x _)
  · change 2 * coshTerm x (1 + 1) < coshTerm _ (1 + 1)
    rw [eq]
    have : 0 < coshTerm x (1 + 1) := by unfold coshTerm; positivity
    norm_num
    linarith

/-! ## Orthogonal truncations and tensor-train causal prefixes -/

/-- Pairwise orthogonal residuals add in squared norm and inherit the sum of their squared error
bounds. -/
theorem tt_rss : ∀ (t m : ℕ) (x y : E m) (r : Fin t → E m) (e : V t),
  x - y = ∑ i, r i → (∀ i j, i ≠ j → inner ℝ (r i) (r j) = 0) →
  (∀ i, ‖r i‖ ^ 2 ≤ (e i) ^ 2) → ‖x - y‖ ^ 2 = ∑ i, ‖r i‖ ^ 2 ∧ ‖x - y‖ ^ 2 ≤ ∑ i, (e i) ^ 2 := by
  intro t m x y r e h horth hb
  have heq : ‖x - y‖ ^ 2 = ∑ i, ‖r i‖ ^ 2 := by
    rw [h, ← real_inner_self_eq_norm_sq, sum_inner]
    apply Finset.sum_congr rfl
    intro i _
    rw [inner_sum, Finset.sum_eq_single i, real_inner_self_eq_norm_sq]
    · intro j _ hj
      exact horth i j (Ne.symm hj)
    · simp
  exact ⟨heq, heq.trans_le (Finset.sum_le_sum fun i _ => hb i)⟩

/-- The natural number represented by `b`, read most significant bit first. -/
def valBits {L : ℕ} (b : Fin L → Bool) := (List.ofFn b).foldl (fun a k => 2 * a + k.toNat) 0

/-- Right multiplication of the row vector `v` by `M`. -/
def rowStep {χ : ℕ} (v : V χ) (M : Mx χ) : V χ := fun j => ∑ i, v i * M i j

/-- The row obtained by multiplying `v` by the matrices selected by successive bits of `b`. -/
def wordRow {L χ : ℕ} (G : Fin L → Bool → Mx χ) (b : Fin L → Bool) (v : V χ) :=
  (List.ofFn (fun i => G i (b i))).foldl rowStep v

/-- The sum of word rows through `b` in binary order, computed by a two-state recurrence. -/
def prefixRow {L χ : ℕ} (G : Fin L → Bool → Mx χ) (b : Fin L → Bool) (v : V χ) : V χ :=
  let p := (List.ofFn (fun i => (G i, b i))).foldl (fun (p : V χ × V χ) gb =>
    (rowStep p.1 (gb.1 gb.2), rowStep p.2 (gb.1 false) + rowStep p.2 (gb.1 true) +
      (if gb.2 then rowStep p.1 (gb.1 false) else 0))) (v, 0)
  p.1 + p.2

private theorem val_last {L : ℕ} (b : Fin (L + 1) → Bool) :
    valBits b = 2 * valBits (fun i => b i.castSucc) + (b (Fin.last L)).toNat := by
  rw [valBits, List.ofFn_succ', List.concat_eq_append, List.foldl_append]
  rfl

private theorem val_inj (L : ℕ) : Function.Injective (valBits (L := L)) := by
  induction L with
  | zero => intro _ _ _; exact Subsingleton.elim _ _
  | succ L ih =>
    intro a b h
    rw [val_last, val_last] at h
    have eq : valBits (fun i => a i.castSucc) = valBits (fun i => b i.castSucc) ∧
        a (Fin.last L) = b (Fin.last L) := by
      cases ha : a (Fin.last L) <;> cases hb : b (Fin.last L) <;> simp [ha, hb] at h ⊢ <;> omega
    exact funext (Fin.lastCases eq.2 (congrFun (ih eq.1)))

private theorem word_last {L χ : ℕ} (G : Fin (L + 1) → Bool → Mx χ) (b : Fin (L + 1) → Bool)
    (v : V χ) : wordRow G b v = rowStep (wordRow (fun i => G i.castSucc) (fun i => b i.castSucc) v)
      (G (Fin.last L) (b (Fin.last L))) := by
  rw [wordRow, List.ofFn_succ', List.concat_eq_append, List.foldl_append]
  rfl

private def strictRow {L χ : ℕ} (G : Fin L → Bool → Mx χ) (b : Fin L → Bool) (v : V χ) :=
  ∑ c ∈ univ.filter (fun c => valBits c < valBits b), wordRow G c v

private theorem strict_last {L χ : ℕ} (G : Fin (L + 1) → Bool → Mx χ) (b : Fin (L + 1) → Bool)
    (v : V χ) :
    let H (i : Fin L) := G i.castSucc
    let a (i : Fin L) := b i.castSucc
    let M := G (Fin.last L)
    strictRow G b v = rowStep (strictRow H a v) (M false) + rowStep (strictRow H a v) (M true) +
      (if b (Fin.last L) then rowStep (wordRow H a v) (M false) else 0) := by
  intro H a M
  have lin (s : Finset (Fin L → Bool)) (m : Mx χ) :
      rowStep (∑ c ∈ s, wordRow H c v) m = ∑ c ∈ s, rowStep (wordRow H c v) m := by
    funext j
    simp only [rowStep, Finset.sum_apply, sum_mul]
    exact sum_comm
  unfold strictRow
  rw [lin, lin]
  simp only [sum_filter]
  rw [← Equiv.sum_comp (Fin.snocEquiv (fun _ : Fin (L + 1) => Bool)),
    Fintype.sum_prod_type_right, ← sum_add_distrib]
  let term c := if b (Fin.last L) then rowStep (wordRow H c v) (M false) else 0
  rw [show (if b (Fin.last L) then rowStep (wordRow H a v) (M false) else 0) =
      ∑ c, if c = a then term c else 0 by simp [term], ← sum_add_distrib]
  apply sum_congr rfl
  intro c _
  have vb (k : Bool) : valBits ((Fin.snocEquiv (fun _ : Fin (L + 1) => Bool)) (k, c)) =
      2 * valBits c + k.toNat := by rw [val_last]; simp [Fin.snocEquiv_apply]
  have wb (k : Bool) : wordRow G ((Fin.snocEquiv (fun _ : Fin (L + 1) => Bool)) (k, c)) v =
      rowStep (wordRow H c v) (M k) := by rw [word_last]; simp [Fin.snocEquiv_apply, H, M]
  simp only [Fintype.sum_bool, vb, wb, val_last b]
  change (if 2 * valBits c + true.toNat < 2 * valBits a + (b (Fin.last L)).toNat then _ else _) +
    (if 2 * valBits c + false.toNat < 2 * valBits a + (b (Fin.last L)).toNat then _ else _) = _
  rcases lt_trichotomy (valBits c) (valBits a) with h | h | h
  · have hn : c ≠ a := fun e => h.ne (congrArg valBits e)
    cases b (Fin.last L) <;> simp [h, hn] <;> split_ifs <;> first | omega | abel
  · obtain rfl := val_inj L h
    cases hb : b (Fin.last L) <;> simp [term, hb, H, M]
  · have hn : c ≠ a := fun e => h.ne (congrArg valBits e.symm)
    cases hb : b (Fin.last L) <;> simp [h.not_gt, hn, show ¬2 * valBits c < 2 * valBits a + 1 by omega,
      show ¬2 * valBits c < 2 * valBits a by omega, show ¬2 * valBits c + 1 < 2 * valBits a by omega]

/-- The two-state tensor-train contraction sums precisely the binary words up to the query index,
inclusively. -/
theorem qtt_prefix : ∀ (L χ : ℕ) (G : Fin L → Bool → Mx χ) (b : Fin L → Bool) (v : V χ),
  prefixRow G b v = ∑ c ∈ univ.filter (fun c => valBits c ≤ valBits b), wordRow G c v := by
  intro L χ G b v
  let step (p : V χ × V χ) (gb : (Bool → Mx χ) × Bool) :=
    (rowStep p.1 (gb.1 gb.2), rowStep p.2 (gb.1 false) + rowStep p.2 (gb.1 true) +
      (if gb.2 then rowStep p.1 (gb.1 false) else 0))
  have eq : (List.ofFn (fun i => (G i, b i))).foldl step (v, 0) =
      (wordRow G b v, strictRow G b v) := by
    induction L with
    | zero => simp [wordRow, strictRow, valBits]
    | succ L ih =>
      rw [List.ofFn_succ', List.concat_eq_append, List.foldl_append]
      simp only [List.foldl_cons, List.foldl_nil, ih (fun i => G i.castSucc) (fun i => b i.castSucc),
        step, word_last G b, strict_last G b]
  change ((List.ofFn _).foldl step (v, 0)).1 + ((List.ofFn _).foldl step (v, 0)).2 = _
  rw [eq]
  unfold strictRow
  rw [show wordRow G b v = ∑ c, if c = b then wordRow G c v else 0 by simp,
    sum_filter, ← sum_add_distrib, sum_filter]
  apply sum_congr rfl
  intro c _
  by_cases h : c = b
  · simp [h]
  · have hn := fun he => h (val_inj L he)
    rcases lt_or_gt_of_ne hn with hl | hl <;> simp [h, hl.le, hl, hl.not_ge, hl.not_gt]

/-! ## Spectral, sign, permutation, and channel bounds -/

/-- In complex dimension at least two, an eigenvector spans a proper invariant line. -/
theorem finite_invariant_line : ∀ (d : ℕ) (T : Matrix (Fin d) (Fin d) ℂ), 2 ≤ d →
  ∃ (v : Fin d → ℂ) (mu : ℂ), v ≠ 0 ∧ T.mulVec v = mu • v ∧
    Submodule.span ℂ {v} ≠ ⊤ := by
  intro d T hd
  have : Nonempty (Fin d) := ⟨⟨0, by omega⟩⟩
  obtain ⟨μ, hμ⟩ := Module.End.exists_eigenvalue T.mulVecLin
  obtain ⟨v, hv, hne⟩ := hμ.exists_hasEigenvector
  refine ⟨v, μ, hne, (Module.End.mem_eigenspace_iff.mp hv), ?_⟩
  intro ht
  have h := finrank_span_singleton (K := ℂ) hne
  rw [ht, finrank_top] at h
  simp at h
  omega

/-- A finite real key Gram matrix admits an orthogonal diagonalization with nonnegative
eigenvalues. -/
theorem gram_spectral : ∀ (n d : ℕ) (K : Matrix (Fin n) (Fin d) ℝ),
  ∃ (U : Mx d) (ev : V d), U.transpose * U = 1 ∧ (∀ i, 0 ≤ ev i) ∧
    K.transpose * K = U * Matrix.diagonal ev * U.transpose := by
  intro n d K
  have h := Matrix.isHermitian_conjTranspose_mul_self K
  refine ⟨h.eigenvectorUnitary, h.eigenvalues, ?_, Matrix.eigenvalues_conjTranspose_mul_self_nonneg K, ?_⟩
  · simpa [Matrix.star_eq_conjTranspose] using Unitary.coe_star_mul_self h.eigenvectorUnitary
  · simpa [Unitary.conjStarAlgAut_apply, Matrix.star_eq_conjTranspose] using h.spectral_theorem

/-- The pair of Rudin–Shapiro polynomials at each stage, evaluated at `z`. -/
def rs (z : ℂ) : ℕ → ℂ × ℂ
  | 0 => (1, 1)
  | n + 1 => let (p, q) := rs z n
           (p + z ^ (2 ^ n) * q, p - z ^ (2 ^ n) * q)

/-- The integer coefficient lists of the two Rudin–Shapiro polynomials at each stage. -/
def rsCoeffs : ℕ → List ℤ × List ℤ
  | 0 => ([1], [1])
  | n + 1 => let (p, q) := rsCoeffs n
           (p++q, p++q.map Neg.neg)

/-- The Rudin–Shapiro recurrence conserves pair energy on the unit circle and yields a crest bound
of √2 after length normalization. -/
theorem rs_crest : ∀ (k : ℕ) (z : ℂ), ‖z‖ = 1 →
  ‖(rs z k).1‖ ^ 2 + ‖(rs z k).2‖ ^ 2 = 2 * (2 : ℝ) ^ k ∧
  ‖(rs z k).1‖ ≤ Real.sqrt (2 * (2 : ℝ) ^ k) ∧
  (rsCoeffs k).1.length = 2 ^ k ∧ ∀ c ∈ (rsCoeffs k).1, c = 1 ∨ c= -1 := by
  intro k z hz
  have energy : ‖(rs z k).1‖ ^ 2 + ‖(rs z k).2‖ ^ 2 = 2 * (2 : ℝ) ^ k := by
    induction k with
    | zero => norm_num [rs]
    | succ k ih =>
      simp only [rs, ← Complex.normSq_eq_norm_sq] at ih ⊢
      rw [Complex.normSq_add, Complex.normSq_sub, Complex.normSq_mul, map_pow,
        Complex.normSq_eq_norm_sq z, hz, one_pow, one_pow, one_mul, pow_succ (2 : ℝ) k]
      linarith
  have coeff : (rsCoeffs k).1.length = 2 ^ k ∧ (rsCoeffs k).2.length = 2 ^ k ∧
      ∀ c ∈ (rsCoeffs k).1 ++ (rsCoeffs k).2, c = 1 ∨ c= -1 := by
    clear energy
    induction k with
    | zero => simp [rsCoeffs]
    | succ k ih =>
      obtain ⟨hp, hq, hs⟩ := ih
      simp only [List.mem_append, or_imp, forall_and] at hs
      simp only [rsCoeffs, List.length_append, List.length_map, hp, hq, pow_succ, Nat.mul_two,
        true_and, List.mem_append, List.mem_map, or_imp, forall_and]
      grind
  refine ⟨energy, Real.le_sqrt_of_sq_le (by linarith [sq_nonneg ‖(rs z k).2‖]), coeff.1, ?_⟩
  exact fun c hc => coeff.2.2 c (List.mem_append_left _ hc)

/-- A common permutation preserves inner products and support size. Counting the pair switches
gives the exact sweep cost. -/
theorem shuffle_cost : ∀ (d k : ℕ) (σ : Equiv.Perm (Fin (2 ^ d))) (x y : V (2 ^ d)),
  dot (x ∘ σ) (y ∘ σ) = dot x y ∧
  (univ.filter (fun i => x (σ i) ≠ 0)).card = (univ.filter (fun i => x i ≠ 0)).card ∧
  (0 < d → k * 2 ^ (d - 1) * 2 = k * 2 ^ d) := by
  intro d k σ x y
  refine ⟨Equiv.sum_comp σ (fun i => x i * y i), ?_, ?_⟩
  · simp only [card_filter]
    exact Equiv.sum_comp σ (fun i => if x i ≠ 0 then 1 else 0)
  · cases d with
    | zero => omega
    | succ d => simp [pow_succ, mul_assoc]

/-- Rowwise error strictly below one against the identity forces the factor width to reach the
channel count. -/
theorem needle_factor : ∀ (n r : ℕ) (U : Matrix (Fin n) (Fin r) ℝ)
  (V₀ : Matrix (Fin r) (Fin n) ℝ),
  (∀ i, ∑ j, |(U * V₀) i j - (1 : Mx n) i j| < 1) → n ≤ r := by
  intro n r U V₀ h
  have hd : (U * V₀).det ≠ 0 := by
    apply det_ne_zero_of_sum_row_lt_diag
    intro i
    have hi := h i
    rw [← sum_erase_add _ _ (mem_univ i)] at hi
    have eq : (∑ j ∈ univ.erase i, |(U * V₀) i j - (1 : Mx n) i j|) =
        ∑ j ∈ univ.erase i, ‖(U * V₀) i j‖ := by
      apply sum_congr rfl
      intro j hj
      simp [Matrix.one_apply_ne (Ne.symm (ne_of_mem_erase hj)), Real.norm_eq_abs]
    rw [eq, Matrix.one_apply_eq] at hi
    rw [Real.norm_eq_abs]
    linarith [neg_abs_le ((U * V₀) i i - 1), le_abs_self ((U * V₀) i i)]
  have hr := (Matrix.rank_mul_le_left U V₀).trans (Matrix.rank_le_card_width U)
  simpa [Matrix.rank_of_det_ne_zero hd] using hr

/-- Unit diagonal and bounded off-diagonal entries give a quantitative lower bound on rank. -/
theorem perturbed_identity : ∀ (n : ℕ) (A : Mx n) (ε : ℝ),
  (∀ i, A i i = 1) → (∀ i j, i ≠ j → |A i j| ≤ ε) →
  (n : ℝ) ≤ (A.rank : ℝ) * (1 + ((n : ℝ) - 1) * ε ^ 2) := by
  intro n A ε diag off
  rcases n with _ | k
  · have h0 : A.rank = 0 := Nat.le_zero.mp (by simpa using Matrix.rank_le_card_width A)
    simp [h0]
  let c : ℝ := 1 + k * ε ^ 2
  have hc : 0 < c := by dsimp [c]; positivity
  have row (j : Fin (k + 1)) :
      (∑ i, ((c • (1 : Mx (k + 1)) - A) i j) ^ 2) ≤ (c - 1) ^ 2 + k * ε ^ 2 := by
    rw [← sum_erase_add _ _ (mem_univ j)]
    simp only [Matrix.sub_apply, Matrix.smul_apply, Matrix.one_apply_eq, smul_eq_mul, mul_one, diag]
    have h := sum_le_sum (s := univ.erase j) (f := fun i => (c * (1 : Mx (k + 1)) i j - A i j) ^ 2) (g := fun _ => ε ^ 2)
      (fun i hi => by
        have hn := ne_of_mem_erase hi
        have hh := off i j hn
        simpa [Matrix.one_apply_ne hn] using
          (sq_le_sq' (by linarith [neg_abs_le (A i j)]) (by linarith [le_abs_self (A i j)]) :
            (A i j) ^ 2 ≤ ε ^ 2))
    simpa [card_erase_of_mem, add_comm] using add_le_add_right h ((c - 1) ^ 2)
  have bound := sum_le_sum (s := univ) fun j _ => row j
  have loss := GDNContractiveQuantAndDecay.low_rank_identity_loss c A (le_refl A.rank)
  have hr : A.rank ≤ k + 1 := by simpa using Matrix.rank_le_card_width A
  rw [Nat.cast_sub hr] at loss
  change _ ≤ ∑ j, ∑ i, _ at loss
  have comb := loss.trans bound
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, Nat.cast_succ] at comb ⊢
  have eq : (c - 1) ^ 2 + k * ε ^ 2 = c ^ 2 - c := by dsimp [c]; ring
  rw [eq] at comb
  apply le_of_mul_le_mul_right (a := c) _ hc
  dsimp [c] at *
  nlinarith

/-- The coordinates of `p` are nonnegative and sum to one. -/
def pmf {n : ℕ} (p : V n) := (∀ i, 0 ≤ p i) ∧ ∑ i, p i = 1

/-- The Shannon entropy of `p` using the natural logarithm. -/
def entropy {n : ℕ} (p : V n) := -(∑ i, p i * Real.log (p i))

/-- The total variation distance, half the sum of the absolute coordinate differences. -/
def tv {n : ℕ} (p q : V n) := (∑ i, |p i - q i|) / 2

/-- The uniform law attains maximum entropy on the noiseless needle channel, whose distinct rows
have unit total variation. -/
theorem needle_channel : ∀ n : ℕ, 2 ≤ n →
  IsGreatest {s : ℝ | ∃ p : V n, pmf p ∧ s = entropy p} (Real.log n) ∧
  ∀ (i j : Fin n), i ≠ j →
    tv (fun k => if k = i then 1 else 0) (fun k => if k = j then 1 else 0) = 1 := by
  intro n hn
  have h : 0 < (n : ℝ) := by exact_mod_cast (show 0 < n by omega)
  constructor
  · constructor
    · refine ⟨fun _ => (n : ℝ)⁻¹, ⟨fun _ => (inv_pos.mpr h).le, ?_⟩, ?_⟩
      · simp [h.ne']
      · simp [entropy, Real.log_inv, h.ne']
    · rintro _ ⟨p, ⟨hp, hs⟩, rfl⟩
      have term (i) : -(p i * Real.log (p i)) ≤
          p i * Real.log n + (n : ℝ)⁻¹ - p i := by
        rcases (hp i).eq_or_lt with he | hi
        · simp [← he, h.le]
        have hg := Real.log_le_sub_one_of_pos (inv_pos.mpr (mul_pos h hi))
        rw [Real.log_inv, Real.log_mul h.ne' hi.ne'] at hg
        have eq : p i * ((n : ℝ) * p i)⁻¹ = (n : ℝ)⁻¹ := by field_simp
        nlinarith [mul_le_mul_of_nonneg_left hg hi.le]
      have hh := sum_le_sum (s := univ) fun i _ => term i
      simpa [entropy, sum_neg_distrib, sum_sub_distrib, sum_add_distrib, ← sum_mul, hs, h.ne'] using hh
  · intro i j hij
    have entry (k : Fin n) : |(if k = i then (1 : ℝ) else 0) - (if k = j then 1 else 0)| =
        (if k = i then 1 else 0) + (if k = j then 1 else 0) := by
      split_ifs <;> simp_all
    simp [tv, entry, sum_add_distrib]

end

end MLResearch.GQAAdjacentFieldTransfers
