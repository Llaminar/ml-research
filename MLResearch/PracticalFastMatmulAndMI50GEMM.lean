/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.MoEPrefetchAndExactSuperaccumulators
import Mathlib.Data.Int.NatAbs
import Mathlib.LinearAlgebra.Matrix.Bilinear
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# Practical fast bilinear matrix multiplication on MI50

A Brent coefficient tests a pair of matrix units. Integer coefficients act centrally,
so the same certificate works for rectangular blocks with ordered multiplication.
The finite witnesses include their linear circuits. Issue and traffic comparisons
are per-card models of one padded or aligned level.
-/

namespace MLResearch.PracticalFastMatmulAndMI50GEMM

open Finset

variable {M K N P S : Type*}

/-- One triple of factor maps, indexed by multiplication and matrix coordinate. -/
structure Factors (M K N P S : Type*) where
  /-- Left encoder. -/
  U : P → M × K → S
  /-- Right encoder. -/
  V : P → K × N → S
  /-- Decoder, stored by rank term. -/
  W : P → M × N → S

/-- Entry of the schoolbook tensor on three matrix units. -/
def delta [DecidableEq M] [DecidableEq K] [DecidableEq N] [Zero S] [One S]
    (x : M × K) (y : K × N) (z : M × N) : S :=
  if x.1 = z.1 ∧ x.2 = y.1 ∧ y.2 = z.2 then 1 else 0

/-- The full set of coefficient identities for ordinary matrix multiplication. -/
def Brent [DecidableEq M] [DecidableEq K] [DecidableEq N] [Fintype P] [CommRing S]
    (f : Factors M K N P S) : Prop :=
  ∀ x y z, ∑ r, f.U r x * f.V r y * f.W r z = delta x y z

section Algebra

variable [Fintype M] [Fintype K] [Fintype N] [Fintype P]
variable [DecidableEq M] [DecidableEq K] [DecidableEq N] [CommRing S]
variable {E F G : Type*} [AddCommGroup E] [AddCommGroup F] [AddCommGroup G]
variable [Module S E] [Module S F] [Module S G]

/-- Execute the encoders, ordered bilinear products and decoder. -/
def execute (f : Factors M K N P S) (mul : E →ₗ[S] F →ₗ[S] G)
    (a : M × K → E) (b : K × N → F) (z : M × N) : G :=
  ∑ r, f.W r z • mul (∑ x, f.U r x • a x) (∑ y, f.V r y • b y)

private theorem contract (f : Factors M K N P S) (hf : Brent f)
    (mul : E →ₗ[S] F →ₗ[S] G) (a : M × K → E) (b : K × N → F) (z : M × N) :
    execute f mul a b z = ∑ j, mul (a (z.1, j)) (b (j, z.2)) := by
  unfold Brent at hf
  unfold execute
  simp only [map_sum, map_smul, LinearMap.sum_apply, LinearMap.smul_apply, Finset.smul_sum,
    smul_smul]
  rw [sum_comm]
  apply Eq.trans (Finset.sum_congr rfl (fun _ _ => sum_comm ..))
  simp_rw [← Finset.sum_smul, mul_left_comm, ← mul_assoc]
  simp_rw [show ∀ (r : P) x y, f.V r y * f.W r z * f.U r x =
    f.U r x * f.V r y * f.W r z by intros; ring, hf]
  simp [Fintype.sum_prod_type, delta, ite_smul, ite_and, Finset.sum_ite_irrel]

private theorem test_units (f : Factors M K N P S)
    (h : ∀ a b z, execute f (LinearMap.mul S S) a b z =
      ∑ j, a (z.1, j) * b (j, z.2)) : Brent f := by
  intro x y z
  have he := h (fun p => if p = x then 1 else 0) (fun p => if p = y then 1 else 0) z
  simp only [execute, smul_eq_mul, mul_ite, mul_one, mul_zero, sum_ite_eq', mem_univ,
    ite_true, LinearMap.mul_apply'] at he
  by_cases hi : x.1 = z.1 <;> by_cases hj : x.2 = y.1 <;> by_cases hl : y.2 = z.2 <;>
    simpa [Prod.ext_iff, delta, ite_and, ite_mul, mul_ite, hi, hj, hl,
      Ne.symm, Finset.sum_ite_irrel, mul_comm, mul_left_comm, mul_assoc] using he

/-- Exact scalar multiplication on all inputs is equivalent to the Brent equations. -/
theorem brent_iff_mul (f : Factors M K N P S) :
    Brent f ↔ ∀ (a : Matrix M K S) (b : Matrix K N S) z,
      execute f (LinearMap.mul S S) (Function.uncurry a) (Function.uncurry b) z =
        (a * b) z.1 z.2 := by
  refine ⟨fun h a b z => contract f h _ _ _ z, fun h => test_units f ?_⟩
  intro a b z
  exact h (Function.curry a) (Function.curry b) z

/-- Universal rectangular block correctness, with the scalar-algebra transfer in the
second conjunct. Singleton integer blocks suffice to recover the coefficient equations. -/
theorem integer_brent_iff_universal_block_mul (f : Factors M K N P ℤ)
    (g : Factors M K N P S) (mul : E →ₗ[S] F →ₗ[S] G) :
    (Brent f ↔ ∀ (T : Type) [Ring T] (p q s : ℕ)
      (a : M × K → Matrix (Fin p) (Fin q) T) (b : K × N → Matrix (Fin q) (Fin s) T) z,
      execute f (mulLinearMap ℤ) a b z = ∑ j, a (z.1, j) * b (j, z.2)) ∧
    (Brent g → ∀ a b z, execute g mul a b z = ∑ j, mul (a (z.1, j)) (b (j, z.2))) := by
  refine ⟨⟨fun hf _ _ _ _ _ => contract f hf _, fun h => test_units f ?_⟩, fun hg => contract g hg mul⟩
  intro a b z
  let entry : Matrix (Fin 1) (Fin 1) ℤ →+ ℤ := ⟨⟨fun t => t 0 0, rfl⟩, fun _ _ => rfl⟩
  have hm (X Y : Matrix (Fin 1) (Fin 1) ℤ) : entry (X * Y) = entry X * entry Y := by
    change (X * Y) 0 0 = X 0 0 * Y 0 0
    simp [Matrix.mul_apply]
  let lift (t : ℤ) : Matrix (Fin 1) (Fin 1) ℤ := fun _ _ => t
  have he := congrArg entry (h ℤ 1 1 1 (lift ∘ a) (lift ∘ b) z)
  unfold execute at he ⊢
  rw [map_sum, map_sum] at he
  convert he using 1
  · apply sum_congr rfl
    intro r _
    rw [map_zsmul]
    congr 1
    rw [show ∀ X Y, entry (mulLinearMap ℤ X Y) = entry X * entry Y from hm]
    conv_rhs => simp only [map_sum, map_zsmul]
    rfl
  · apply sum_congr rfl
    intro j _
    exact (hm (lift (a (z.1, j))) (lift (b (j, z.2)))).symm

end Algebra

/-! ## Linear circuits and finite certificates -/

/-- Signed one-based distances from the newest wire. Zero reads the additive identity. -/
def readWire {A : Type*} [AddCommGroup A] (w : List A) (i : ℤ) : A :=
  let x := w[i.natAbs - 1]?.getD 0
  if i = 0 then 0 else if i < 0 then -x else x

/-- Each pair appends one sum of two signed earlier wires. -/
structure Circuit where
  /-- Binary gates in issue order. -/
  gates : List (ℤ × ℤ)
  /-- Signed wires selected as results. -/
  outputs : Array ℤ
  deriving Inhabited

/-- Interpret a gate list from an initial bank of input wires. -/
def wires {A : Type*} [AddCommGroup A] (w : List A) : List (ℤ × ℤ) → List A
  | [] => w
  | (i, j) :: gs => wires ((readWire w i + readWire w j) :: w) gs

/-- Read the selected outputs after all gates have issued. -/
def Circuit.run {A : Type*} [AddCommGroup A] (c : Circuit) (w : List A) : List A :=
  let bank := wires w.reverse c.gates
  c.outputs.toList.map (readWire bank)

private theorem read_map {A B : Type*} [AddCommGroup A] [AddCommGroup B]
    (f : A →+ B) (w : List A) (i : ℤ) :
    readWire (w.map f) i = f (readWire w i) := by
  simp only [readWire, List.getElem?_map]
  cases w[i.natAbs - 1]? <;> split_ifs <;> simp

private theorem wires_map {A B : Type*} [AddCommGroup A] [AddCommGroup B]
    (f : A →+ B) (gs : List (ℤ × ℤ)) (w : List A) :
    wires (w.map f) gs = (wires w gs).map f := by
  induction gs generalizing w with
  | nil => rfl
  | cons g gs ih => simp [wires, read_map, ← map_add, ← List.map_cons, ih]

/-- Flipping a shared factor preserves each coefficient in every orientation. Linear
interpretation of the symbolic wire bank commutes with execution, including signed copies. -/
theorem flip_and_linear_circuit_certificate_sound {T A B : Type*} [CommRing T]
    (u v v' w w' s : T) [AddCommGroup A] [AddCommGroup B] (f : A →+ B)
    (c : Circuit) (inputs : List A) :
    (u*v*w + u*v'*w' = u*(v+s*v')*w + u*v'*(w'-s*w)) ∧
    ((-u)*(-v)*w = u*v*w ∧ u*v*w = v*w*u ∧ u*v*w = w*v*u) ∧
    c.run (inputs.map f) = (c.run inputs).map f ∧
    (wires inputs c.gates).length = inputs.length + c.gates.length := by
  refine ⟨by ring, ⟨by ring, by ring, by ring⟩, ?_, ?_⟩
  · simp [Circuit.run, wires_map, ← List.map_reverse, List.map_map, Function.comp_def, read_map]
  · induction c.gates generalizing inputs with
    | nil => simp [wires]
    | cons g gs ih => simp [wires, ih, Nat.add_comm, Nat.add_left_comm]

/-- A row stores its coefficients as little-endian ternary digits, with digit two for minus one. -/
def trit (row i : ℕ) : ℤ :=
  match row / 3 ^ i % 3 with
  | 0 => 0
  | 1 => 1
  | _ => -1

/-- Coefficient table and executable linear circuit for one stage. -/
structure Stage where
  /-- One packed row per result. -/
  rows : Array ℕ
  /-- Shared additions and signed aliases. -/
  circuit : Circuit

/-- Lookup in a packed factor map. -/
def Stage.coeff (s : Stage) (row i : ℕ) : ℤ := trit (s.rows[row]?.getD 0) i

/-- Check all columns of the circuit on the integer coordinate vectors. -/
def Stage.Agrees (s : Stage) (width height : ℕ) : Prop :=
  s.rows.size = height ∧ s.circuit.outputs.size = height ∧
  ∀ i : Fin width, s.circuit.run ((List.range width).map fun j => if j = i.val then 1 else (0 : ℤ)) =
    (List.range height).map (fun j => s.coeff j i)

/-- Execution norm, the largest absolute row sum of this stage. -/
def Stage.norm (s : Stage) (width : ℕ) : ℕ :=
  (s.rows.map fun row => ((List.range width).map fun i => (trit row i).natAbs).sum).foldl max 0

/-- Three straight-line stages, with output rows oriented for decoding. -/
structure Scheme where
  /-- Activation forms. -/
  left : Stage
  /-- Weight forms. -/
  right : Stage
  /-- Reconstructed outputs. -/
  out : Stage

/-- Row-major integer factor maps of a concrete schedule. -/
def Scheme.factors (c : Scheme) (m k n r : ℕ) : Factors (Fin m) (Fin k) (Fin n) (Fin r) ℤ :=
  ⟨fun i x => c.left.coeff i (x.1.val * k + x.2.val),
   fun i y => c.right.coeff i (y.1.val * n + y.2.val),
   fun i z => c.out.coeff (z.1.val * n + z.2.val) i⟩

/-- Arithmetic, executable gate counts and the three growth certificates. -/
def Profile (c : Scheme) (m k n r a b d u v w : ℕ) : Prop :=
  Brent (c.factors m k n r) ∧
  c.left.Agrees (m*k) r ∧ c.right.Agrees (k*n) r ∧ c.out.Agrees r (m*n) ∧
  (c.left.circuit.gates.length, c.right.circuit.gates.length, c.out.circuit.gates.length) =
    (a, b, d) ∧ (c.left.norm (m*k), c.right.norm (k*n), c.out.norm r) = (u, v, w)

/-- Only rank terms with two live input coefficients contribute to a matrix-unit test. -/
def activeRanks (c : Scheme) (x y r : ℕ) : List (ℕ × ℤ) :=
  ((List.range r).map fun p => (p, c.left.coeff p x * c.right.coeff p y)).filter (·.2 != 0)

/-- Check all outputs together for each pair of matrix units. -/
def checkTensor (c : Scheme) (m k n r : ℕ) : Bool :=
  (List.range (m*k)).all fun x => (List.range (k*n)).all fun y =>
    let active := activeRanks c x y r
    (List.range (m*n)).all fun z =>
      (active.map (fun p => p.2 * c.out.coeff z p.1)).sum ==
        (if x/k = z/n ∧ x%k = y/n ∧ y%n = z%n then 1 else 0)

private theorem active_sum (c : Scheme) (x y z r : ℕ) :
    ((activeRanks c x y r).map (fun p => p.2 * c.out.coeff z p.1)).sum =
      ∑ p : Fin r, c.left.coeff p x * c.right.coeff p y * c.out.coeff z p := by
  induction r with
  | zero => simp [activeRanks]
  | succ r ih =>
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last, ← ih]
    simp only [activeRanks, List.range_succ, List.map_append, List.filter_append, List.sum_append,
      List.map_cons, List.map_nil]
    by_cases h : c.left.coeff r x * c.right.coeff r y = 0 <;> simp [h]

private theorem finite_brent (c : Scheme) (m k n r : ℕ) (h : checkTensor c m k n r = true) :
    Brent (c.factors m k n r) := by
  rintro ⟨i,j⟩ ⟨a,b⟩ ⟨s,t⟩
  simp only [checkTensor, List.all_eq_true, List.mem_range, beq_iff_eq] at h
  have flat {d e : ℕ} (v : Fin d) (w : Fin e) : v.val*e+w.val < d*e :=
    (Nat.add_lt_add_left w.isLt _).trans_le (by simpa [Nat.succ_mul] using Nat.mul_le_mul_right e v.isLt)
  have test := h _ (flat i j) _ (flat a b) _ (flat s t)
  rw [active_sum] at test
  have div {e : ℕ} (v : ℕ) (w : Fin e) : (v*e+w.val)/e = v := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (Nat.zero_lt_of_lt w.isLt), Nat.div_eq_of_lt w.isLt, Nat.zero_add]
  simpa [Scheme.factors, delta, div, Nat.mod_eq_of_lt, Fin.ext_iff] using test

/-- square55 factor rows and signed linear gate lists in row-major coordinates. -/
def square55 : Scheme := ⟨
  ⟨#[265, 1939, 1, 2187, 1, 13141, 15331, 6561, 6313, 262, 6561, 22, 243, 481, 27, 729, 729,
      495, 13144, 1774, 3, 81, 427],
   ⟨[(-4, 7), (-1, 10), (1, 10), (1, -7), (1, -5), (1, -13), (2, 8), (5, -12), (1, -14),
      (1, -12), (1, -12), (-16, 19), (-1, 3)],
    #[11, 4, 22, 15, 22, 8, 7, 14, 3, 12, 14, 10, 17, 5, 19, 16, 16, 13, 9, 1, 21, 18, 6]⟩⟩,
  ⟨#[9747, 64, 6570, 81, 2920, 6804, 243, 729, 27, 13663, 2187, 9477, 2187, 10, 3, 3, 9, 730,
      9720, 55, 9828, 81, 550],
   ⟨[(1, 7), (2, 5), (9, 11), (1, -9), (7, 13), (-11, 14), (1, -5), (4, -11), (4, 10),
      (1, -3), (2, 18), (2, -17), (1, -16), (4, 18)],
    #[5, 11, 14, 19, 4, 13, 18, 17, 20, 8, 16, 2, 16, 12, 22, 22, 21, 10, 3, 9, 1, 19, 7]⟩⟩,
  ⟨#[905186422, 3745635617, 387836514, 3146804563, 10465667613, 33017290395, 87703080, 14407983,
      818188047],
   ⟨[(-5, -13), (1, 19), (-18, 1), (15, 1), (27, -15), (1, 19), (12, 1), (14, 4), (30, 1),
      (-19, -21), (1, 2), (9, 5), (-16, 7), (1, 3), (-29, 13), (1, -5), (35, 19),
      (1, -11), (27, 20), (1, 30), (40, 28), (1, 34), (43, -19), (24, 27), (1, -38),
      (1, -17), (43, -44), (1, 20)],
    #[17, 11, 6, 15, 9, 3, 13, 7, 1]⟩⟩⟩

/-- strassen factor rows and signed linear gate lists in row-major coordinates. -/
def strassen : Scheme := ⟨
  ⟨#[28, 36, 1, 27, 4, 11, 57],
   ⟨[(4, -2), (5, 4), (6, 3), (6, -4), (6, 5)],
    #[3, 1, 9, 6, 4, -5, 2]⟩⟩,
  ⟨#[28, 1, 57, 11, 27, 4, 36],
   ⟨[(4, -2), (5, 4), (6, 3), (6, -4), (6, 5)],
    #[3, 9, 2, -5, 6, 4, 1]⟩⟩,
  ⟨#[919, 90, 30, 259],
   ⟨[(7, -3), (8, -7), (8, 6), (8, 6), (9, 6), (9, 6), (6, 1), (6, 3)],
    #[2, 5, 6, 1]⟩⟩⟩

/-- winograd factor rows and signed linear gate lists in row-major coordinates. -/
def winograd : Scheme := ⟨
  ⟨#[1, 3, 76, 27, 36, 38, 19],
   ⟨[(2, 1), (1, -5), (6, -4), (6, -2)],
    #[8, 7, 1, 5, 4, 3, 2]⟩⟩,
  ⟨#[1, 9, 27, 52, 5, 34, 33],
   ⟨[(3, -4), (2, -1), (3, -5), (2, -5)],
    #[8, 6, 5, 1, 4, 3, 2]⟩⟩,
  ⟨#[4, 334, 1027, 1054],
   ⟨[(7, 2), (1, 2), (2, 5), (10, 9), (2, 9), (4, -9), (5, 9)],
    #[4, 3, 2, 1]⟩⟩⟩

/-- ksCore factor rows and signed linear gate lists in row-major coordinates. -/
def ksCore : Scheme := ⟨
  ⟨#[27, 9, 3, 1, 21, 5, 33],
   ⟨[(3, -2), (4, -5), (3, -5)],
    #[4, 5, 6, 7, 3, 2, 1]⟩⟩,
  ⟨#[27, 9, 3, 1, 33, 21, 5],
   ⟨[(1, -3), (4, -3), (5, -6)],
    #[4, 5, 6, 7, 3, 2, 1]⟩⟩,
  ⟨#[108, 1305, 732, 487],
   ⟨[(4, 3), (6, 4), (1, -4), (1, 4), (10, 5), (12, -7)],
    #[6, 3, 2, 1]⟩⟩⟩

/-- ksOrdinary factor rows and signed linear gate lists in row-major coordinates. -/
def ksOrdinary : Scheme := ⟨
  ⟨#[30, 45, 48, 1, 3, 50, 9],
   ⟨[(3, 1), (3, -1), (6, 1), (5, -4)],
    #[4, -1, -3, 8, 7, -2, 6]⟩⟩,
  ⟨#[30, 45, 48, 1, 9, 3, 50],
   ⟨[(3, 1), (3, -1), (6, 1), (5, -4)],
    #[4, -1, -3, 8, 6, 7, -2]⟩⟩,
  ⟨#[108, 582, 1639, 184],
   ⟨[(5, 3), (8, -1), (8, -2), (9, 2), (8, 7), (7, 3), (7, -5)],
    #[3, -2, -1, 4]⟩⟩⟩

/-- extraColumn factor rows and signed linear gate lists in row-major coordinates. -/
def extraColumn : Scheme := ⟨
  ⟨#[1, 3, 76, 27, 36, 38, 19, 1, 3, 9, 27],
   ⟨[(4, -2), (2, -1), (5, -1), (5, 4)],
    #[8, 7, 2, 5, 1, 3, 4, 8, 7, 6, 5]⟩⟩,
  ⟨#[1, 27, 81, 142, 5, 88, 87, 9, 243, 9, 243],
   ⟨[(6, -5), (3, 1), (7, -4), (6, -2)],
    #[10, 7, 6, -1, -4, 3, -2, 8, 5, 8, 5]⟩⟩,
  ⟨#[4, 334, 8748, 1027, 1054, 78732],
   ⟨[(11, 6), (8, 1), (13, 12), (12, 2), (12, -4), (10, -1), (11, 5), (11, 10), (10, 9)],
    #[7, 6, 2, 4, 3, 1]⟩⟩⟩

/-- extraRow factor rows and signed linear gate lists in row-major coordinates. -/
def extraRow : Scheme := ⟨
  ⟨#[1, 3, 27, 52, 11, 46, 45, 81, 243, 81, 243],
   ⟨[(6, -4), (4, 1), (7, -1), (7, -6)],
    #[10, 9, 7, -2, -4, 3, -1, 6, 5, 6, 5]⟩⟩,
  ⟨#[1, 9, 70, 27, 30, 32, 7, 1, 9, 3, 27],
   ⟨[(4, -3), (2, -1), (5, 3), (5, -2)],
    #[8, 6, 1, 5, 2, 3, 4, 8, 6, 7, 5]⟩⟩,
  ⟨#[4, 1027, 334, 1054, 8748, 78732],
   ⟨[(11, 6), (8, 1), (13, 12), (12, 2), (12, -4), (10, -1), (11, 5), (11, 10), (10, 9)],
    #[7, 4, 6, 3, 2, 1]⟩⟩⟩

/-- extraInner factor rows and signed linear gate lists in row-major coordinates. -/
def extraInner : Scheme := ⟨
  ⟨#[1, 3, 220, 81, 108, 110, 55, 9, 9, 243, 243],
   ⟨[(6, -3), (3, -1), (7, -1), (6, 5)],
    #[10, 9, 2, 6, 1, 3, 4, 8, 8, 5, 5]⟩⟩,
  ⟨#[1, 9, 27, 52, 5, 34, 33, 81, 243, 81, 243],
   ⟨[(6, -5), (4, 1), (7, -5), (7, -2)],
    #[10, 8, 7, -1, -4, 3, -2, 6, 5, 6, 5]⟩⟩,
  ⟨#[2191, 6895, 20710, 60103],
   ⟨[(11, 6), (8, 1), (13, 12), (12, 6), (12, -4), (10, -1), (11, 7), (11, 5), (10, 3),
      (8, 6), (9, 4)],
    #[4, 2, 3, 1]⟩⟩⟩

/-- hopcroftKerr factor rows and signed linear gate lists in row-major coordinates. -/
def hopcroftKerr : Scheme := ⟨
  ⟨#[4, 1, 36, 10, 55, 332, 81, 490, 27, 30, 396, 243, 99, 153, 249],
   ⟨[(6, 5), (5, -3), (5, 1), (4, -3), (10, -7), (11, 9), (11, -7), (12, 10), (12, 11),
      (11, 6), (11, -8)],
    #[11, 17, 3, 6, 7, 2, 13, -8, 14, 4, 1, 12, -10, -9, -5]⟩⟩,
  ⟨#[27, 55, 3, 4, 30, 11, 9, 38, 165, 108, 405, 243, 582, 408, 524],
   ⟨[(6, -3), (6, -3), (6, -2), (4, 2), (10, -8), (11, 10), (11, 9), (11, -4), (11, 10),
      (11, -10), (11, -8)],
    #[14, 11, 16, 6, 5, -7, 15, 9, 10, 3, -2, 12, 4, 8, -1]⟩⟩,
  ⟨#[4, 26327, 4962306, 213, 13131, 4265379, 5590, 1889577, 177876],
   ⟨[(15, -6), (16, -9), (17, 16), (17, -15), (18, 12), (18, -10), (19, -13), (20, 18),
      (19, -8), (19, -8), (19, -1), (20, -13), (21, 16), (20, -2), (21, 6), (19, 17),
      (20, 17), (20, 4), (15, 11), (15, 3), (15, 5)],
    #[19, 7, 2, -3, 15, -4, 11, 1, 9]⟩⟩⟩

/-- search15 factor rows and signed linear gate lists in row-major coordinates. -/
def search15 : Scheme := ⟨
  ⟨#[243, 567, 27, 468, 171, 414, 9, 489, 30, 61, 7, 70, 163, 487, 1],
   ⟨[(6, -5), (5, -3), (5, -2), (4, 2), (10, -5), (11, -7), (11, -7), (12, 10), (12, -6),
      (12, -6), (12, -11)],
    #[12, 1, 14, -2, 10, 8, 15, 5, 4, -9, 11, 3, 6, 7, 17]⟩⟩,
  ⟨#[280, 10, 27, 243, 252, 253, 1, 324, 84, 138, 189, 3, 12, 199, 196],
   ⟨[(6, 4), (4, -3), (7, -1), (4, 3), (10, -2), (10, 9), (11, 8), (11, 8), (11, 5), (11, 10),
      (10, 9)],
    #[3, 11, 14, 12, 4, 8, 17, 2, 5, 9, 10, 16, 6, 1, 7]⟩⟩,
  ⟨#[4809231, 85311, 11333044, 738, 334620, 1758, 1297, 12224446, 1866],
   ⟨[(13, -6), (11, -10), (16, 1), (10, -3), (19, -5), (16, -3), (11, 3), (9, 3), (23, -7),
      (22, 18), (22, -8), (22, 3), (20, -6), (18, -13), (18, -1), (18, -8), (17, 13),
      (12, -2), (11, 6)],
    #[3, 13, 1, 10, 5, -9, 8, 2, -14]⟩⟩⟩

/-- cyclicHK factor rows and signed linear gate lists in row-major coordinates. -/
def cyclicHK : Scheme := ⟨
  ⟨#[27, 55, 3, 4, 30, 11, 9, 38, 165, 108, 405, 243, 582, 408, 524],
   ⟨[(6, -3), (6, -3), (6, -2), (4, 2), (10, -8), (11, 10), (11, 9), (11, -4), (11, 10),
      (11, -10), (11, -8)],
    #[14, 11, 16, 6, 5, -7, 15, 9, 10, 3, -2, 12, 4, 8, -1]⟩⟩,
  ⟨#[64, 736, 330, 3, 33, 18, 8757, 747, 4563, 27, 486, 7533, 4374, 4617, 729],
   ⟨[(9, -6), (10, -9), (10, -6), (11, -9), (11, -7), (12, 7), (13, 6), (13, -9), (13, -1),
      (14, -7), (14, -12), (15, 14), (15, 11), (14, 8), (15, 3)],
    #[9, 3, 6, 23, -12, -22, 2, -11, -7, 21, -19, 1, -17, 5, 18]⟩⟩,
  ⟨#[2785, 4369662, 2185785, 9588295, 3333159, 5023782],
   ⟨[(10, -8), (6, 3), (17, -2), (16, -2), (18, 16), (17, -8), (17, -3), (18, 5), (18, 17),
      (16, -3), (16, -11), (17, 2), (17, 16), (16, 12), (15, 14), (13, 5), (13, 11),
      (13, 10), (10, 5), (7, 5)],
    #[3, 4, 2, 5, 9, 1]⟩⟩⟩

/-- smirnov factor rows and signed linear gate lists in row-major coordinates. -/
def smirnov : Scheme := ⟨
  ⟨#[6561, 6642, 2920, 29, 5832, 324, 13176, 7290, 81, 4455, 17496, 342, 6570, 730, 6563, 261,
      348, 7047, 5834, 20, 1, 216, 6567],
   ⟨[(9, 3), (8, -5), (7, -1), (5, 3), (13, -5), (14, -11), (15, 13), (15, -5), (16, -9),
      (17, 6), (17, 11), (17, 16), (18, 13), (18, -15), (19, 18), (20, 16), (20, -17),
      (20, 19), (21, 19), (21, 20)],
    #[21, 5, 11, -15, -3, 6, -8, 2, 25, 7, -1, 18, 10, 20, -16, -19, -13, -4, -17, -14, 29, -9,
      -12]⟩⟩,
  ⟨#[785, 2241, 243, 12, 6, 2187, 1, 1, 4461, 192, 27, 4698, 7290, 496, 6562, 9396, 648, 3645,
      492, 6561, 6585, 3, 27],
   ⟨[(5, -2), (9, 8), (6, 2), (12, -6), (13, -8), (14, 6), (14, -6), (15, -12), (16, 12),
      (16, 5), (16, -12), (17, 8), (18, 5), (18, 17), (17, -16), (18, 16), (17, -14),
      (18, -16)],
    #[-7, -8, 22, 17, -26, 20, 27, 27, -12, 6, 24, 16, 3, 9, 13, 2, -5, -4, -10, 19, 1, 26, 24]⟩⟩,
  ⟨#[63934478066, 430644780, 10072932804, 129141871, 20920713210, 19772984142, 120286, 144426,
      3880586718],
   ⟨[(19, -5), (22, 1), (17, -4), (7, 6), (27, -8), (28, -18), (29, -23), (29, -1), (30, -21),
      (29, -6), (29, 25), (29, -4), (30, -11), (31, 11), (30, -17), (31, 10), (30, 8),
      (29, -15), (30, 25), (30, -15), (30, -6), (30, -2), (31, -22), (31, 14), (30, 13),
      (26, 4), (25, -23), (17, 11), (16, 10), (12, 6), (10, 8)],
    #[-6, 3, 5, 7, 18, 2, 16, 4, 1]⟩⟩⟩

/-- rect20 factor rows and signed linear gate lists in row-major coordinates. -/
def rect20 : Scheme := ⟨
  ⟨#[5, 405, 18, 96, 582, 82, 432, 15, 29, 81, 87, 434, 108, 2, 243, 8, 455, 628, 15, 194],
   ⟨[(5, -2), (7, -4), (6, -2), (5, -4), (9, -8), (6, -3), (6, -5), (13, -12), (14, 13),
      (15, 11), (13, -7), (14, 13), (13, 6), (12, -8), (13, 11)],
    #[-8, -12, -19, 13, -10, 6, 5, -11, -14, 17, -15, -1, 4, -21, 16, -7, -2, -3, -11, 9]⟩⟩,
  ⟨#[1, 246, 6643, 354458, 354294, 59832, 7, 59049, 59340, 2405, 298890, 118590, 27, 59796,
      400709, 59778, 98415, 39854, 82, 19926],
   ⟨[(12, 8), (7, 3), (13, 9), (10, 6), (16, 1), (7, 3), (18, -17), (17, -2), (18, -7),
      (18, -2), (19, -9), (20, -16), (17, -11), (17, -9), (18, 14), (18, -17), (17, -3),
      (18, 17), (19, 6), (19, 8)],
    #[32, 18, 6, -3, -21, -10, 14, 22, 11, -1, 2, -15, 29, -12, -4, 19, -5, -16, 20, 17]⟩⟩,
  ⟨#[774840998, 172367678, 30294324, 803677113, 3233287181, 2453664563, 2493429, 775392237],
   ⟨[(20, -3), (18, 3), (18, -1), (17, 3), (24, 22), (24, -12), (25, 7), (22, -2), (23, -19),
      (22, -6), (23, -15), (23, -4), (23, 20), (23, 18), (23, -22), (24, 19), (23, 6),
      (23, -17), (20, 14), (20, -2), (19, 12), (19, -2), (20, 10), (20, 17), (15, 9),
      (14, 11), (13, 6)],
    #[-9, 3, 11, -1, 6, -4, -2, 5]⟩⟩⟩

/-- rect26 factor rows and signed linear gate lists in row-major coordinates. -/
def rect26 : Scheme := ⟨
  ⟨#[729, 2916, 243, 810, 4698, 324, 4401, 4401, 27, 27, 756, 4725, 1467, 36, 2910, 561, 1236,
      21, 489, 163, 1, 730, 244, 10, 2893, 4],
   ⟨[(7, -3), (6, -2), (8, -2), (7, 6), (12, -8), (13, 12), (14, 12), (15, 10), (16, 10),
      (16, -15), (16, -12), (17, 16), (17, 14), (18, 11), (18, 16), (19, 14), (18, -14),
      (19, 18), (19, -15), (19, -18), (19, 17), (19, 6), (18, 3)],
    #[25, 6, 26, 9, -5, 20, 22, 22, 28, 28, 11, 3, 13, 12, -2, -10, 7, 14, 23, 19, 31, 15, 16, 17,
      1, 18]⟩⟩,
  ⟨#[25342983, 34012224, 163, 4401, 4782969, 9570313, 14351094, 12227520, 1069443, 12269559,
      24984288, 4785156, 413343, 39855, 4377, 46416, 45927, 4617, 51600, 64, 119565, 122499,
      5104, 122475, 3, 5103],
   ⟨[(4, 2), (16, -8), (13, -1), (18, -12), (17, -13), (15, -14), (14, -4), (8, -7), (17, 10),
      (17, 2), (13, -10), (27, -3), (28, -24), (29, -26), (30, 9), (29, -21), (30, 3),
      (29, 12), (29, -27), (29, -4), (29, 21), (29, -25), (30, -29), (29, -19), (30, -21),
      (31, -30), (31, -17), (24, 17), (24, -2), (23, 19), (24, 13)],
    #[3, -24, 19, 27, 33, 20, 11, 4, 10, 2, 22, 23, 6, -29, 28, 25, 9, 13, 1, 15, -12, -8, 17, -7,
      46, 26]⟩⟩,
  ⟨#[1726377598584, 282571641342, 1321501031226, 481187125640, 251040, 239423448, 58113074025,
      250967],
   ⟨[(22, -15), (19, -17), (14, 2), (23, 2), (6, -2), (30, -2), (24, 19), (24, 16), (11, -4),
      (35, -14), (36, -33), (35, -6), (36, -16), (36, -18), (36, -1), (36, -4), (37, -20),
      (36, -10), (33, 3), (33, 18), (31, -3), (32, -29), (32, -2), (30, -29), (30, -16),
      (26, 19), (27, 2), (27, 24), (26, -23), (25, -23), (23, 1), (23, 22), (22, 5),
      (21, 12), (20, 18), (16, 4), (14, 8), (14, 3), (13, 5)],
    #[-1, 9, 13, -4, 21, -3, -2, -7]⟩⟩⟩

/-- rect29 factor rows and signed linear gate lists in row-major coordinates. -/
def rect29 : Scheme := ⟨
  ⟨#[10, 3132, 14580, 731, 21, 7776, 11361, 2274, 108, 2349, 4782, 738, 2301, 13131, 1459, 2403,
      15309, 13365, 2193, 3032, 2205, 243, 567, 729, 7830, 18, 54, 2187, 2673],
   ⟨[(8, -2), (7, 6), (11, -5), (8, -3), (8, -5), (12, -6), (10, -3), (10, -3), (10, -7),
      (9, -8), (19, 17), (19, -18), (19, -14), (20, 16), (20, -7), (20, -17), (21, -20),
      (21, -19), (21, 19), (22, 11), (22, -21), (19, 12), (17, -16)],
    #[13, 4, -5, -21, 12, 16, -1, 20, 22, -8, 17, 10, -14, 18, 21, 15, 3, 19, -23, -2, -11, 27, 7,
      26, -9, -30, -29, 25, -6]⟩⟩,
  ⟨#[1, 3, 78732, 27, 162, 157518, 249318, 484904, 972, 2436, 483327, 78734, 1982, 72171, 3,
      1947, 19683, 393687, 648, 73, 39447, 258066, 2187, 78750, 54, 13285, 1983, 40095, 24057],
   ⟨[(3, 2), (11, 10), (9, 8), (7, -5), (16, -3), (10, 6), (17, -4), (4, -2), (20, -8),
      (21, -13), (21, -15), (21, -11), (21, -13), (22, 13), (22, -5), (23, -11),
      (24, -19), (25, 24), (25, -8), (25, -4), (26, -23), (26, -24), (25, -10), (24, -20),
      (24, 19), (24, 19), (24, 22), (20, -8)],
    #[40, 39, 28, 37, -36, -15, 5, 1, 26, 10, 21, -20, -2, -25, 39, 22, 31, -6, -11, 24, 12, 4, 33,
      -17, -37, -14, 3, 8, -7]⟩⟩,
  ⟨#[847288609606, 15255102662292, 7822795229227, 45795601818369, 35628365935737,
      61067570742855, 36182376098028, 324270949788, 850820389200, 15251309767794, 7813926889380,
      45764217450504],
   ⟨[(14, 2), (28, -25), (23, -2), (23, 10), (12, 3), (6, 2), (35, -31), (35, 5), (35, -21),
      (27, -18), (27, -21), (24, -12), (24, 8), (19, -15), (17, -9), (4, 3), (42, -1),
      (43, -4), (43, 33), (42, -26), (42, -6), (42, 31), (41, -12), (42, 39), (40, -15),
      (38, -18), (37, 35), (35, -25), (35, 33), (34, -29), (34, -22), (35, 25), (31, 18),
      (31, -28), (30, 6), (29, 26), (29, 18), (29, 24), (28, 21), (23, 20), (20, 18),
      (20, 6), (19, 3), (19, 13), (18, 8), (18, 5), (17, 14), (9, 6)],
    #[17, 4, 1, -6, 3, 15, -2, 14, 5, -23, -11, 33]⟩⟩⟩

/-- rect30 factor rows and signed linear gate lists in row-major coordinates. -/
def rect30 : Scheme := ⟨
  ⟨#[9, 3132, 14580, 731, 21, 7776, 11361, 2274, 108, 2349, 4782, 738, 2301, 13131, 1459, 2403,
      15309, 13365, 2193, 3032, 2205, 243, 567, 729, 7830, 18, 54, 2187, 2673, 1],
   ⟨[(8, -2), (7, 6), (11, -5), (8, -3), (8, -5), (12, -6), (10, -3), (10, -3), (10, -7),
      (9, -8), (18, -17), (18, -13), (19, 15), (19, -6), (19, -16), (20, -19), (20, -18),
      (20, 18), (21, 10), (21, -20), (18, 11), (16, -15)],
    #[29, 4, -5, -20, 12, 15, -1, 19, 21, -8, 16, 10, -13, 17, 20, 14, 3, 18, -22, -2, -11, 26, 7,
      25, -9, -29, -28, 24, -6, 31]⟩⟩,
  ⟨#[1, 3, 78732, 27, 162, 157518, 249318, 484904, 972, 2436, 483327, 78734, 1982, 72171, 3,
      1947, 19683, 393687, 648, 73, 39447, 258066, 2187, 78750, 54, 13285, 1983, 40095, 24057,
      1],
   ⟨[(3, 2), (11, 10), (9, 8), (7, -5), (16, -3), (10, 6), (17, -4), (4, -2), (20, -8),
      (21, -13), (21, -15), (21, -11), (21, -13), (22, 13), (22, -5), (23, -11),
      (24, -19), (25, 24), (25, -8), (25, -4), (26, -23), (26, -24), (25, -10), (24, -20),
      (24, 19), (24, 19), (24, 22), (20, -8)],
    #[40, 39, 28, 37, -36, -15, 5, 1, 26, 10, 21, -20, -2, -25, 39, 22, 31, -6, -11, 24, 12, 4, 33,
      -17, -37, -14, 3, 8, -7, 40]⟩⟩,
  ⟨#[69477665974489, 15255102662292, 76453172594110, 45795601818369, 35628365935737,
      61067570742855, 36182376098028, 324270949788, 850820389200, 15251309767794, 7813926889380,
      45764217450504],
   ⟨[(15, 3), (29, -26), (24, -2), (24, 11), (13, 3), (7, 2), (36, -32), (36, 5), (36, -22),
      (28, -19), (28, -22), (25, -13), (25, 8), (20, -16), (18, -9), (16, 9), (5, 4),
      (44, -1), (45, -5), (45, 35), (44, -28), (44, -7), (44, 33), (43, -13), (44, 41),
      (42, -16), (40, -19), (39, 37), (37, -26), (37, 35), (36, -30), (36, -23), (37, 17),
      (32, 19), (32, -29), (31, 6), (29, 17), (29, 24), (29, 28), (24, 21), (23, 20),
      (20, 18), (20, 4), (19, 3), (19, 13), (18, 9), (18, 5), (17, 14), (9, 6)],
    #[17, 4, 1, -6, 3, 15, -2, 14, 5, -23, -12, 33]⟩⟩⟩

local macro "certify_profile" : tactic => `(tactic|
  refine ⟨finite_brent _ _ _ _ _ (by decide +kernel), ?_, ?_, ?_, ?_, ?_⟩ <;>
    (try unfold Stage.Agrees) <;> decide +kernel)

/-- Original Strassen uses seven products and eighteen binary gates. -/
theorem strassen7_original_certificate : Profile strassen 2 2 2 7 5 5 8 2 2 4 := by certify_profile

/-- Shared Winograd wires save three additions and give input norms four. -/
theorem winograd7_certificate : Profile winograd 2 2 2 7 4 4 7 4 4 4 := by certify_profile


/-- Integer forward change of four block coordinates, in row-major order. -/
def ksBasis : Matrix (Fin 4) (Fin 4) ℤ :=
  !![1,0,0,0; 0,1,-1,1; 0,0,-1,1; 0,1,0,1]

/-- Integer inverse, also used on reconstructed blocks. -/
def ksInverse : Matrix (Fin 4) (Fin 4) ℤ :=
  !![1,0,0,0; 0,1,-1,0; 0,-1,0,1; 0,-1,1,1]

/-- Pulling the three core maps back through the unimodular basis gives an ordinary
Brent triple. The core costs twelve gates before basis conversions. -/
theorem karstadtSchwartz7_conjugated_certificate :
    Profile ksOrdinary 2 2 2 7 4 4 7 4 4 4 ∧
    ksBasis * ksInverse = 1 ∧ ksInverse * ksBasis = 1 ∧
    ksBasis.det = -1 ∧ ksInverse.det = -1 ∧
    ksCore.left.Agrees 4 7 ∧ ksCore.right.Agrees 4 7 ∧ ksCore.out.Agrees 7 4 ∧
    (ksCore.left.circuit.gates.length, ksCore.right.circuit.gates.length,
      ksCore.out.circuit.gates.length) = (3, 3, 6) ∧
    (ksCore.left.norm 4, ksCore.right.norm 4, ksCore.out.norm 7) = (2, 2, 4) ∧
    ∀ r : Fin 7, ∀ j : Fin 4,
      ksOrdinary.left.coeff r j = ∑ i : Fin 4, ksCore.left.coeff r i * ksBasis i j ∧
      ksOrdinary.right.coeff r j = ∑ i : Fin 4, ksCore.right.coeff r i * ksBasis i j ∧
      ksOrdinary.out.coeff j r = ∑ i : Fin 4, ksInverse j i * ksCore.out.coeff i r := by
  refine ⟨by certify_profile, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · funext i j
    fin_cases i <;> fin_cases j <;> rfl
  · funext i j
    fin_cases i <;> fin_cases j <;> rfl
  · norm_num [ksBasis, Matrix.det_succ_row_zero, Fin.sum_univ_succ, Matrix.submatrix]
  · norm_num [ksInverse, Matrix.det_succ_row_zero, Fin.sum_univ_succ, Matrix.submatrix]
  all_goals
    try unfold Stage.Agrees
    decide +kernel

/-- Extending the columns, rows or inner dimension saves one of twelve products. -/
theorem rank11_three_orientations :
    Profile extraColumn 2 2 3 11 4 4 9 4 4 4 ∧
    Profile extraRow 3 2 2 11 4 4 9 4 4 4 ∧
    Profile extraInner 2 3 2 11 4 4 11 4 4 5 := by
  exact ⟨by certify_profile, by certify_profile, by certify_profile⟩

/-- The 43- and 41-add schedules, together with the cyclic Hopcroft–Kerr schedule. -/
theorem rank15_hopcroftKerr_and_search_variant :
    Profile hopcroftKerr 3 2 3 15 11 11 21 4 4 4 ∧
    Profile search15 3 2 3 15 11 11 19 4 4 8 ∧
    Profile cyclicHK 2 3 3 15 11 15 20 4 3 6 ∧
    ∀ r : Fin 15, (∀ j l, (cyclicHK.factors 2 3 3 15).U r (j,l) =
      (hopcroftKerr.factors 3 2 3 15).V r (j,l)) ∧
      (∀ l i, (cyclicHK.factors 2 3 3 15).V r (l,i) =
      (hopcroftKerr.factors 3 2 3 15).W r (i,l)) ∧
      (∀ j i, (cyclicHK.factors 2 3 3 15).W r (j,i) =
      (hopcroftKerr.factors 3 2 3 15).U r (i,j)) := by
  exact ⟨by certify_profile, by certify_profile, by certify_profile, by decide +kernel⟩

/-- Both rank-23 square circuits, with their distinct addition and operand-growth costs.
The 55-gate lists are the program of Karunaratne and Idamekorala (arXiv:2607.28676).
The second table is Smirnov's 139-nonzero integer tensor. -/
theorem rank23_square_two_cost_profiles :
    Profile square55 3 3 3 23 13 14 28 8 6 11 ∧
    Profile smirnov 3 3 3 23 20 18 31 4 4 7 := by
  exact ⟨by certify_profile, by certify_profile⟩

/-- The 20-, 26- and 29-product rectangular triples and the split first term of rank 30. -/
theorem rectangular20_26_29_certificates :
    Profile rect20 2 3 4 20 15 20 27 6 5 7 ∧
    Profile rect26 2 4 4 26 23 31 39 6 7 12 ∧
    Profile rect29 3 3 4 29 23 28 48 6 9 12 ∧
    Profile rect30 3 3 4 30 22 28 49 6 9 12 ∧
    (∀ x : Fin 9, rect30.left.coeff 29 x = (if x = 0 then rect29.left.coeff 0 x else 0) ∧
      rect30.left.coeff 0 x + rect30.left.coeff 29 x = rect29.left.coeff 0 x) ∧
    (∀ y : Fin 12, rect30.right.coeff 29 y = rect29.right.coeff 0 y ∧
      rect30.out.coeff y 29 = rect29.out.coeff y 0) ∧
    (∀ r : Fin 29, (∀ x : Fin 9, r ≠ 0 → rect30.left.coeff r x = rect29.left.coeff r x) ∧
      ∀ y : Fin 12, rect30.right.coeff r y = rect29.right.coeff r y ∧
        rect30.out.coeff y r = rect29.out.coeff y r) := by
  exact ⟨by certify_profile, by certify_profile, by certify_profile, by certify_profile,
    by decide +kernel, by decide +kernel, by decide +kernel⟩


/-- Tensor product of linear maps with paired row and column indices. -/
def pairRows {I J X Y : Type*} (u : I → X → ℤ) (v : J → Y → ℤ)
    (r : I × J) (x : X × Y) : ℤ := u r.1 x.1 * v r.2 x.2

/-- Kronecker composition groups the two row, inner and column indices separately. -/
def Factors.kron {M' K' N' P' : Type*}
    (f : Factors M K N P ℤ) (g : Factors M' K' N' P' ℤ) :
    Factors (M × M') (K × K') (N × N') (P × P') ℤ :=
  ⟨fun r x => pairRows f.U g.U r ((x.1.1,x.2.1),(x.1.2,x.2.2)),
   fun r y => pairRows f.V g.V r ((y.1.1,y.2.1),(y.1.2,y.2.2)),
   fun r z => pairRows f.W g.W r ((z.1.1,z.2.1),(z.1.2,z.2.2))⟩

/-- Absolute sum of a coefficient row. -/
def mass {X : Type*} [Fintype X] (u : X → ℤ) : ℕ := ∑ x, (u x).natAbs

/-- Largest absolute row sum. Transpose a decoder before taking this norm. -/
def rowNorm {I X : Type*} [Fintype I] [Fintype X] (u : I → X → ℤ) : ℕ :=
  univ.sup (fun r => mass (u r))

private theorem tensor_norm {I J X Y : Type*} [Fintype I] [Fintype J] [Fintype X] [Fintype Y]
    [Nonempty I] [Nonempty J] (u : I → X → ℤ) (v : J → Y → ℤ) :
    rowNorm (pairRows u v) = rowNorm u * rowNorm v := by
  have hm (r : I × J) : mass (pairRows u v r) = mass (u r.1) * mass (v r.2) := by
    simp [mass, Fintype.sum_prod_type, pairRows, Int.natAbs_mul, sum_mul, mul_sum]
    exact sum_comm
  obtain ⟨i, _, hi⟩ := univ.exists_mem_eq_sup univ_nonempty (fun r => mass (u r))
  obtain ⟨j, _, hj⟩ := univ.exists_mem_eq_sup univ_nonempty (fun r => mass (v r))
  apply le_antisymm (Finset.sup_le fun r _ => (hm r).le.trans
    (Nat.mul_le_mul (le_sup (f := fun i => mass (u i)) (mem_univ r.1))
      (le_sup (f := fun j => mass (v j)) (mem_univ r.2))))
  simpa only [rowNorm, hi, hj, hm] using
    (le_sup (s := univ) (f := fun r => mass (pairRows u v r)) (mem_univ (i,j)))

private theorem kron_sound {M' K' N' P' : Type*} [DecidableEq M] [DecidableEq K] [DecidableEq N]
    [DecidableEq M'] [DecidableEq K'] [DecidableEq N'] [Fintype P] [Fintype P']
    {f : Factors M K N P ℤ} {g : Factors M' K' N' P' ℤ} (hf : Brent f) (hg : Brent g) :
    Brent (f.kron g) := by
  rintro ⟨⟨i,i'⟩,⟨j,j'⟩⟩ ⟨⟨a,a'⟩,⟨b,b'⟩⟩ ⟨⟨s,s'⟩,⟨t,t'⟩⟩
  simp only [Factors.kron, pairRows, Fintype.sum_prod_type]
  simp_rw [show ∀ u v w x y z : ℤ, u*x*(v*y)*(w*z) = (u*v*w)*(x*y*z) by intros; ring,
    ← mul_sum, ← sum_mul]
  rw [hf, hg]
  simp only [delta, Prod.mk.injEq]
  split_ifs <;> simp_all

/-- Cycle the modes, transposing the old output and left input. -/
def Factors.cycle (f : Factors M K N P ℤ) : Factors K N M P ℤ :=
  ⟨f.V, fun r y => f.W r y.swap, fun r z => f.U r z.swap⟩

private theorem cycle_sound [DecidableEq M] [DecidableEq K] [DecidableEq N] [Fintype P]
    {f : Factors M K N P ℤ} (h : Brent f) : Brent f.cycle := by
  rintro ⟨j,l⟩ ⟨t,i⟩ ⟨b,s⟩
  simpa [Factors.cycle, delta, mul_comm, mul_left_comm, mul_assoc, eq_comm, and_comm,
    and_left_comm] using h (s,b) (j,l) (i,t)

private theorem square_exponent (v r : ℝ) (hv : 1 < v) (hr : 0 < r) (d : ℕ) :
    (v^d)^(3*Real.log r/Real.log v) = (r^3)^d := by
  have hpos := zero_lt_one.trans hv
  have hbase : v ^ (3*Real.log r/Real.log v) = r^3 := by
    rw [Real.rpow_def_of_pos hpos, show Real.log v * (3*Real.log r/Real.log v) = Real.log (r^3) by
      rw [Real.log_pow]
      field_simp [(Real.log_pos hv).ne']
      ring, Real.exp_log (by positivity)]
  rw [← Real.rpow_natCast_mul hpos.le, mul_comm, Real.rpow_mul_natCast hpos.le, hbase]

/-- Outer gates operate on whole blocks. Each outer product runs one full inner circuit. -/
def stagedAdds (outer inner : Scheme) (m k n : ℕ) : ℕ :=
  outer.left.circuit.gates.length*m*k + outer.right.circuit.gates.length*k*n +
    outer.out.circuit.gates.length*m*n + outer.left.rows.size *
      (inner.left.circuit.gates.length+inner.right.circuit.gates.length+inner.out.circuit.gates.length)

/-- A composed Brent sum and every paired encoder or decoder norm factor exactly.
Three cyclic orientations have square side equal to the base volume and cubed rank. -/
theorem kronecker_brent_cost_and_growth {M' K' N' P' I J X Y : Type*}
    [DecidableEq M] [DecidableEq K] [DecidableEq N] [DecidableEq M'] [DecidableEq K']
    [DecidableEq N'] [Fintype P] [Fintype P'] {f : Factors M K N P ℤ} {g : Factors M' K' N' P' ℤ}
    (hf : Brent f) (hg : Brent g) [Fintype I] [Fintype J] [Fintype X] [Fintype Y]
    [Nonempty I] [Nonempty J] (u : I → X → ℤ) (v : J → Y → ℤ) (m k n r : ℕ) :
    Brent (f.kron g) ∧ rowNorm (pairRows u v) = rowNorm u * rowNorm v ∧
    Brent ((hopcroftKerr.factors 3 2 3 15).kron (strassen.factors 2 2 2 7)) ∧
    Brent ((hopcroftKerr.factors 3 2 3 15).kron (winograd.factors 2 2 2 7)) ∧
    (3*2,2*2,3*2,15*7) = (6,4,6,(105 : ℕ)) ∧
    (hopcroftKerr.left.norm 6 * strassen.left.norm 4, hopcroftKerr.right.norm 6 * strassen.right.norm 4,
      hopcroftKerr.out.norm 15 * strassen.out.norm 7) = (8,8,16) ∧
    (hopcroftKerr.left.norm 6 * winograd.left.norm 4, hopcroftKerr.right.norm 6 * winograd.right.norm 4) =
      (16,16) ∧
    144 - 105 = (39 : ℕ) ∧ stagedAdds hopcroftKerr strassen 2 2 2 = 442 ∧
    stagedAdds hopcroftKerr winograd 2 2 2 = 397 ∧
    (m*k*n,k*n*m,n*m*k,r*r*r) = (m*k*n,m*k*n,m*k*n,r^3) ∧
    Brent ((f.kron f.cycle).kron f.cycle.cycle) ∧
    (1 < m*k*n → 0 < r → ∀ d : ℕ, (((m*k*n : ℕ) : ℝ)^d)^(3*Real.log r/Real.log (m*k*n : ℕ)) =
      ((r : ℝ)^3)^d) := by
  refine ⟨kron_sound hf hg, tensor_norm u v, kron_sound rank15_hopcroftKerr_and_search_variant.1.1
    strassen7_original_certificate.1, kron_sound rank15_hopcroftKerr_and_search_variant.1.1
      winograd7_certificate.1, by decide, by decide +kernel, by decide +kernel,
    by decide, by decide, by decide, ?_, kron_sound (kron_sound hf (cycle_sound hf)) (cycle_sound (cycle_sound hf)),
    fun hv hr => square_exponent _ _ (by exact_mod_cast hv) (by exact_mod_cast hr)⟩
  simp [mul_comm, mul_left_comm, pow_succ]

/-! ## Exact integer execution -/

variable {X Y : Type*} {t : ℕ}

/-- One coefficient in the tensor row selected by a recursive leaf. -/
def leafRow (u : P → X → ℤ) (path : Fin t → P) (x : Fin t → X) : ℤ :=
  ∏ i, u (path i) (x i)

/-- Evaluate a recursive encoder on independently selectable scalar coordinates. -/
def form [Fintype X] (u a : X → ℤ) : ℤ := ∑ x, u x * a x

/-- Symmetric integer input box. -/
def InBox (a : X → ℤ) (bound : ℕ) : Prop := ∀ x, |a x| ≤ bound

private theorem form_bound [Fintype X] (u a : X → ℤ) {b : ℕ} (ha : InBox a b) :
    |form u a| ≤ (b * mass u : ℕ) := by
  unfold form mass
  push_cast
  rw [mul_sum]
  exact (abs_sum_le_sum_abs ..).trans (sum_le_sum fun x _ => by
    simpa [abs_mul, mul_comm] using mul_le_mul_of_nonneg_right (ha x) (abs_nonneg (u x)))

private theorem form_attains [Fintype X] (u : X → ℤ) (b : ℕ) :
    ∃ a, InBox a b ∧ form u a = (b * mass u : ℕ) := by
  refine ⟨fun x => if 0 ≤ u x then b else -(b : ℤ), fun x => ?_, ?_⟩
  · dsimp only
    split <;> simp
  · simp only [form, mass, Nat.cast_mul, Nat.cast_sum, Int.natCast_natAbs, mul_sum]
    apply sum_congr rfl
    intro x _
    split_ifs with h <;> simp [abs_of_nonneg, abs_of_neg, h, lt_of_not_ge, mul_comm]

private theorem leaf_mass [Fintype X] (u : P → X → ℤ) (path : Fin t → P) :
    mass (leafRow u path) = ∏ i, mass (u (path i)) := by
  classical
  unfold mass leafRow
  rw [Fintype.prod_sum]
  apply sum_congr rfl
  intro x _
  exact map_prod Int.natAbsHom _ _

/-- The path-specific box bound is attained. Replacing each row mass by its maximum
gives the depth-only bound for either operand encoder. -/
theorem recursive_operand_envelope [Fintype P] [Fintype X]
    (u : P → X → ℤ) (path : Fin t → P) (b : ℕ) :
    (∀ a, InBox a b → |form (leafRow u path) a| ≤ (b * ∏ i, mass (u (path i)) : ℕ)) ∧
    (∃ a, InBox a b ∧ form (leafRow u path) a = (b * ∏ i, mass (u (path i)) : ℕ)) ∧
    b * ∏ i, mass (u (path i)) ≤ b * rowNorm u ^ t := by
  rw [← leaf_mass]
  refine ⟨fun _ => form_bound _ _, form_attains _ _, Nat.mul_le_mul_left _ ?_⟩
  rw [leaf_mass]
  simpa using (prod_le_prod (s := univ) (g := fun _ : Fin t => rowNorm u)
    fun i _ => le_sup (f := fun r => mass (u r)) (mem_univ (path i)))

/-- Maximum of the paired row masses, keeping both operands at the same rank index. -/
def jointMass [Fintype P] [Fintype X] [Fintype Y] (u : P → X → ℤ) (v : P → Y → ℤ) : ℕ :=
  univ.sup fun r => mass (u r) * mass (v r)

/-- Universal signed accumulator safety over independent leaf inputs and all prefixes. -/
def PrefixSafe [Fintype X] [Fintype Y] (u : P → X → ℤ) (v : P → Y → ℤ)
    (t len a b : ℕ) : Prop :=
  ∀ (path : Fin t → P) (A : ℕ → (Fin t → X) → ℤ) (B : ℕ → (Fin t → Y) → ℤ),
    (∀ j, InBox (A j) a) → (∀ j, InBox (B j) b) → ∀ l ≤ len,
    let total := ∑ j ∈ range l, form (leafRow u path) (A j) * form (leafRow v path) (B j)
    (-(2^31) ≤ total ∧ total < 2^31)

/-- Positive extremizers give necessity even at the asymmetric signed endpoint. -/
theorem dot4_uniform_int32_iff [Fintype P] [Nonempty P] [Fintype X] [Fintype Y]
    (u : P → X → ℤ) (v : P → Y → ℤ) (t len a b : ℕ) :
    (PrefixSafe u v t len a b ↔ len*a*b*jointMass u v ^ t < 2^31) ∧
    jointMass (winograd.factors 2 2 2 7).U (winograd.factors 2 2 2 7).V = 9 ∧
    winograd.left.norm 4 * winograd.right.norm 4 = 16 := by
  refine ⟨⟨?_, ?_⟩, by decide +kernel, by decide +kernel⟩
  · intro h
    obtain ⟨r, _, hr⟩ := univ.exists_mem_eq_sup univ_nonempty (fun r => mass (u r) * mass (v r))
    obtain ⟨A,hA,eA⟩ := form_attains (leafRow u (fun _ : Fin t => r)) a
    obtain ⟨B,hB,eB⟩ := form_attains (leafRow v (fun _ : Fin t => r)) b
    have hpos := (h (fun _ => r) (fun _ => A) (fun _ => B) (fun _ => hA) (fun _ => hB) len le_rfl).2
    simp [eA, eB, leaf_mass] at hpos
    rw [jointMass, hr, mul_pow]
    exact_mod_cast (by linarith only [hpos] :
      (len : ℤ)*a*b*((mass (u r) : ℤ)^t*(mass (v r) : ℤ)^t) < 2^31)
  · intro h path A B hA hB l hl
    let μ := jointMass u v
    have pair : mass (leafRow u path) * mass (leafRow v path) ≤ μ ^ t := by
      rw [leaf_mass, leaf_mass, ← prod_mul_distrib]
      simpa using (prod_le_prod (s := univ) (g := fun _ : Fin t => μ)
        fun i _ => le_sup (f := fun r => mass (u r) * mass (v r)) (mem_univ (path i)))
    have bound (j : ℕ) : |form (leafRow u path) (A j) * form (leafRow v path) (B j)| ≤
        ((a*b*μ^t : ℕ) : ℤ) := by
      rw [abs_mul]
      apply (mul_le_mul (form_bound _ _ (hA j)) (form_bound _ _ (hB j)) (abs_nonneg _) (by positivity)).trans
      exact_mod_cast (by nlinarith [Nat.mul_le_mul_left (a*b) pair] :
        a * mass (leafRow u path) * (b * mass (leafRow v path)) ≤ a*b*μ^t)
    have total := (abs_sum_le_sum_abs (fun j => form (leafRow u path) (A j) *
      form (leafRow v path) (B j)) (range l)).trans (sum_le_sum fun j _ => bound j)
    simp only [sum_const, card_range, nsmul_eq_mul] at total
    have cap : l * (a*b*μ^t) < 2^31 := by
      calc
        _ ≤ len * (a*b*μ^t) := Nat.mul_le_mul_right _ hl
        _ = len*a*b*μ^t := by ring
        _ < _ := h
    have hc : (l : ℤ) * ((a*b*μ^t : ℕ) : ℤ) < 2^31 := by exact_mod_cast cap
    exact ⟨by linarith [(abs_le.mp total).1], by linarith [(abs_le.mp total).2]⟩


/-- Multiply two pairs of positive and negative coefficient counts. -/
def signProduct (a b : ℕ × ℕ) : ℕ × ℕ :=
  (a.1*b.1+a.2*b.2, a.1*b.2+a.2*b.1)

/-- Positive and negative coefficient mass. For a ternary row each unit counts one entry. -/
def polarity [Fintype X] (f : X → ℤ) : ℕ × ℕ :=
  (∑ x, (f x).toNat, ∑ x, (-(f x)).toNat)

/-- A single seven-product encoder row on four coordinates. -/
def stageRow (s : Stage) (r : Fin 7) (j : Fin 4) : ℤ := s.coeff r j

private theorem polarity_laws [Fintype X] (f : X → ℤ) :
    (polarity f).1 + (polarity f).2 = mass f ∧
    ((polarity f).1 : ℤ) - (polarity f).2 = ∑ x, f x := by
  simp only [polarity, mass, Nat.cast_sum, ← sum_add_distrib, ← sum_sub_distrib]
  constructor <;> apply sum_congr rfl <;> intro x _ <;> omega

/-- All attainable signed row counts at a depth, merging duplicate pairs. -/
def signCounts (s : Stage) : ℕ → List (ℕ × ℕ)
  | 0 => [(1,0)]
  | t+1 =>
    let rows := (List.finRange 7).map fun r => polarity (stageRow s r)
    ((signCounts s t).flatMap fun a => rows.map (signProduct a)).eraseDups

private theorem sum_leaf [Fintype X] (f : P → X → ℤ) (p : Fin t → P) :
    ∑ x, leafRow f p x = ∏ i, ∑ x, f (p i) x := (Fintype.prod_sum _).symm

private theorem polarity_cons (s : Stage) (path : Fin (t+1) → Fin 7) :
    polarity (leafRow (stageRow s) path) = signProduct
      (polarity (leafRow (stageRow s) (path ∘ Fin.succ))) (polarity (stageRow s (path 0))) := by
  let a := polarity (leafRow (stageRow s) (path ∘ Fin.succ))
  let b := polarity (stageRow s (path 0))
  let c := polarity (leafRow (stageRow s) path)
  obtain ⟨ac, ad⟩ := polarity_laws (leafRow (stageRow s) (path ∘ Fin.succ))
  obtain ⟨bc, bd⟩ := polarity_laws (stageRow s (path 0))
  obtain ⟨cc, cd⟩ := polarity_laws (leafRow (stageRow s) path)
  rw [leaf_mass] at ac cc
  rw [sum_leaf] at ad cd
  simp only [Function.comp_apply] at ac ad
  rw [Fin.prod_univ_succ, ← bc, ← ac] at cc
  rw [Fin.prod_univ_succ, ← bd, ← ad] at cd
  change c.1+c.2 = (b.1+b.2)*(a.1+a.2) at cc
  change (c.1 : ℤ)-c.2 = (b.1-b.2 : ℤ)*(a.1-a.2 : ℤ) at cd
  have cc' : (c.1 : ℤ)+c.2 = (b.1+b.2 : ℤ)*(a.1+a.2 : ℤ) := by exact_mod_cast cc
  change c = signProduct a b
  apply Prod.ext <;> dsimp only [signProduct] <;> zify <;> linarith only [cc', cd]

private theorem counts_exact (s : Stage) (t : ℕ) (c : ℕ × ℕ) :
    c ∈ signCounts s t ↔ ∃ path : Fin t → Fin 7, polarity (leafRow (stageRow s) path) = c := by
  induction t generalizing c with
  | zero =>
    simp [signCounts, polarity, leafRow, eq_comm]
  | succ t ih =>
    simp only [signCounts, List.mem_eraseDups, List.mem_flatMap, List.mem_map,
      List.mem_finRange, true_and]
    constructor
    · rintro ⟨a,ha,_,⟨r,rfl⟩,rfl⟩
      obtain ⟨p,rfl⟩ := (ih a).1 ha
      exact ⟨Fin.cons r p, by rw [polarity_cons]; simp [Function.comp_def]⟩
    · rintro ⟨p,rfl⟩
      rw [polarity_cons]
      exact ⟨_, (ih _).2 ⟨p ∘ Fin.succ,rfl⟩, _, ⟨p 0,rfl⟩, rfl⟩

/-- Exact extrema on independent nibble coordinates, expressed using the two coefficient masses. -/
def NibbleBounds [Fintype X] (u : X → ℤ) : Prop :=
  let p : ℤ := (polarity u).1
  let q : ℤ := (polarity u).2
  let box := fun x : X → ℤ => ∀ i, -8 ≤ x i ∧ x i ≤ 7
  (∀ x, box x → -8*p-7*q ≤ form u x ∧ form u x ≤ 7*p+8*q) ∧
    (∃ x, box x ∧ form u x = -8*p-7*q) ∧ (∃ x, box x ∧ form u x = 7*p+8*q)

private theorem nibble_bounds [Fintype X] (u : X → ℤ) : NibbleBounds u := by
  let pos (x : ℤ) : ℤ := x.toNat
  let neg (x : ℤ) : ℤ := (-x).toNat
  have split (x : ℤ) : x = pos x - neg x := by dsimp [pos, neg]; omega
  have lo (x z : ℤ) (hz : -8 ≤ z ∧ z ≤ 7) : -8*pos x-7*neg x ≤ x*z := by
    have hp : 0 ≤ pos x := by simp [pos]
    have hq : 0 ≤ neg x := by simp [neg]
    nlinarith only [mul_le_mul_of_nonneg_left hz.1 hp, mul_le_mul_of_nonneg_left hz.2 hq,
      congrArg (· * z) (split x)]
  have hi (x z : ℤ) (hz : -8 ≤ z ∧ z ≤ 7) : x*z ≤ 7*pos x+8*neg x := by
    have hp : 0 ≤ pos x := by simp [pos]
    have hq : 0 ≤ neg x := by simp [neg]
    nlinarith only [mul_le_mul_of_nonneg_left hz.2 hp, mul_le_mul_of_nonneg_left hz.1 hq,
      congrArg (· * z) (split x)]
  simp only [NibbleBounds, form, polarity, Nat.cast_sum, mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
  refine ⟨fun x hx => ⟨sum_le_sum fun i _ => lo _ _ (hx i), sum_le_sum fun i _ => hi _ _ (hx i)⟩,
    ⟨fun i => if 0 ≤ u i then -8 else 7, ?_, ?_⟩, ⟨fun i => if 0 ≤ u i then 7 else -8, ?_, ?_⟩⟩
  · intro i
    dsimp only
    split <;> decide
  · apply sum_congr rfl
    intro i _
    dsimp only
    split_ifs <;> omega
  · intro i
    dsimp only
    split <;> decide
  · apply sum_congr rfl
    intro i _
    dsimp only
    split_ifs <;> omega

/-- Magnitudes of the most negative and most positive possible nibble transforms. -/
def nibbleExtrema (s : Stage) (t : ℕ) : ℕ × ℕ :=
  let counts := signCounts s t
  ((counts.map (fun a => 8*a.1+7*a.2)).foldl max 0, (counts.map (fun a => 7*a.1+8*a.2)).foldl max 0)

/-- Exact endpoints of a ternary row on signed nibbles and their recursive Strassen extrema. -/
theorem signed_nibble_strassen_levels (p q : ℕ) :
    (∀ (x : Fin p → ℤ) (y : Fin q → ℤ), (∀ i, -8 ≤ x i ∧ x i ≤ 7) →
      (∀ i, -8 ≤ y i ∧ y i ≤ 7) →
      -8*p-7*q ≤ (∑ i, x i) - (∑ j, y j) ∧ (∑ i, x i) - (∑ j, y j) ≤ 7*p+8*q) ∧
    ((∑ _ : Fin p, (-8 : ℤ)) - ∑ _ : Fin q, 7) = -8*p-7*q ∧
    ((∑ _ : Fin p, (7 : ℤ)) - ∑ _ : Fin q, -8) = 7*p+8*q ∧
    [3,4,5].map (nibbleExtrema strassen.left) = [(64,60),(128,120),(256,240)] ∧
    [3,4,5].map (nibbleExtrema strassen.right) = [(64,60),(128,120),(256,240)] ∧
    (2^3*8, 2^4*7, 7^3, 8^3) = (64,112,343,(512 : ℕ)) ∧
    (∀ s t c, c ∈ signCounts s t ↔ ∃ path : Fin t → Fin 7, polarity (leafRow (stageRow s) path) = c) ∧
    ∀ s t (path : Fin t → Fin 7), NibbleBounds (leafRow (stageRow s) path) := by
  refine ⟨?_, by simp; ring, by simp; ring, by decide +kernel, by decide +kernel, by decide, counts_exact, fun _ _ _ => nibble_bounds _⟩
  intro x y hx hy
  have lo {n : ℕ} (v : Fin n → ℤ) (h : ∀ i, -8 ≤ v i) := sum_le_sum (s := univ) (fun i _ => h i)
  have hi {n : ℕ} (v : Fin n → ℤ) (h : ∀ i, v i ≤ 7) := sum_le_sum (s := univ) (fun i _ => h i)
  have a := lo x (fun i => (hx i).1)
  have b := hi x (fun i => (hx i).2)
  have c := lo y (fun i => (hy i).1)
  have d := hi y (fun i => (hy i).2)
  simp at a b c d
  constructor <;> linarith

/-- Twice the eight unsigned E2M1 values, before applying the shared scale. -/
def twiceE2M1 : Fin 8 → ℤ := ![0,1,2,3,4,6,8,12]

/-- Common dyadic scales factor out of the ordered dot. Three levels and their
direct output reconstruction fit the stated byte and signed-accumulator budgets. -/
theorem mxfp4_common_scale_exact_dot {n : ℕ} (a b : Fin n → ℤ) (ea eb : ℤ) :
    (∑ i, (2^ea * (a i : ℚ)/2) * (2^eb * (b i : ℚ)/2)) =
      (2^ea * 2^eb / 4) * (∑ i, a i * b i : ℤ) ∧
    (∀ i, |twiceE2M1 i| ≤ 12) ∧ 2^3*12 = (96 : ℕ) ∧
    (∀ l : ℕ, l*96^2 < 2^31 ↔ l ≤ 233016) ∧
    10240/2^3 = (1280 : ℕ) ∧ 4^3*1280*96^2 = (754974720 : ℕ) ∧ 754974720 < (2^31 : ℕ) := by
  refine ⟨?_, by decide +kernel, by decide, ?_, by decide, by decide, by decide⟩
  · push_cast
    rw [mul_sum]
    apply sum_congr rfl
    intro i _
    ring
  · intro l
    omega

/-- Full-byte activations have an exact signed quotient and one-bit remainder.
Five two-entry left forms and two singletons give twelve leaf dots. -/
theorem q7_q4_and_signed_carry_split {n : ℕ} (z b : Fin n → ℤ) (hz : ∀ i, |z i| ≤ 254) :
    (∀ i, -128 ≤ z i / 2 ∧ z i / 2 ≤ 127 ∧ (z i % 2 = 0 ∨ z i % 2 = 1)) ∧
    (∑ i, z i * b i) = 2 * (∑ i, (z i / 2) * b i) + ∑ i, z i % 2 * b i ∧
    strassen.left.norm 4 * 63 = 126 ∧ strassen.right.norm 4 * 8 = 16 ∧
    strassen.left.norm 4 * 127 = 254 ∧
    (strassen.left.rows.toList.filter fun row =>
      ((List.range 4).map (fun j => (trit row j).natAbs)).sum = 2).length = 5 ∧
    5*2+2 = (12 : ℕ) := by
  refine ⟨?_, ?_, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, by decide⟩
  · intro i
    obtain ⟨_,_⟩ := abs_le.mp (hz i)
    omega
  · rw [mul_sum, ← sum_add_distrib]
    apply sum_congr rfl
    intro i _
    calc
      _ = (2 * (z i / 2) + z i % 2) * b i := by rw [Int.mul_ediv_add_emod]
      _ = _ := by ring

/-! ## Basis amortization and issue models -/

/-- Recursive scalar additions for a seven-product, four-slot base circuit. -/
def recAdds (q : ℕ) : ℕ → ℕ
  | 0 => 0
  | t+1 => 7 * recAdds q t + q*4^t

private theorem rec_closed (q t : ℕ) : 3 * recAdds q t + q*4^t = q*7^t := by
  induction t with
  | zero => simp [recAdds]
  | succ t ih =>
    simp only [recAdds, pow_succ]
    linarith only [ih]

/-- Closed addition and total-operation counts at every depth, including depth zero. -/
theorem recursive_linear_and_total_counts (q t : ℕ) :
    recAdds q 0 = 0 ∧ recAdds q (t+1) = 7*recAdds q t+q*4^t ∧
    recAdds q t = q*(7^t-4^t)/3 ∧ recAdds 15 t = 5*(7^t-4^t) ∧
    recAdds 12 t = 4*(7^t-4^t) ∧ recAdds 15 t + 7^t = 6*7^t-5*4^t ∧
    recAdds 12 t + 7^t = 5*7^t-4*4^t ∧
    (recAdds 15 1+7,recAdds 12 1+7) = (22,19) := by
  have h := rec_closed q t
  have h₁ := rec_closed 15 t
  have h₂ := rec_closed 12 t
  simp only [Nat.mul_sub]
  exact ⟨rfl, rfl, by omega, by omega, by omega, by omega, by omega, rfl⟩

/-- Four-point fibers visited by one pass over every tensor axis. -/
def axisFibers (t : ℕ) : ℕ := t * 4^(t-1)

/-- Average additions with two online basis changes and one shared weight change. -/
def averageAdds (t jobs : ℕ) : ℚ :=
  ((jobs * (recAdds 12 t + 6 * axisFibers t) + 3 * axisFibers t : ℕ) : ℚ) / jobs

/-- Three in-place additions realize each direction. A fixed weight transform is
charged once across all jobs. -/
theorem fixed_weight_basis_amortized_adds (x : Fin 4 → ℤ) (t jobs : ℕ) (hj : 0 < jobs) :
    ksBasis.mulVec x = ![x 0, x 1 + (x 3 - x 2), x 3 - x 2, x 1 + x 3] ∧
    ksInverse.mulVec x = ![x 0, x 1-x 2, x 3-x 1, x 3-(x 1-x 2)] ∧
    averageAdds t jobs = 4*((7:ℚ)^t-4^t)+(6+3/jobs)*axisFibers t ∧
    recAdds 12 1+6*axisFibers 1 = 18 ∧ averageAdds 4 2 = 10500 ∧ recAdds 15 4 = 10725 ∧
    averageAdds 5 1 < recAdds 15 5 := by
  refine ⟨?_, ?_, ?_, by decide, by decide +kernel, by decide, by decide +kernel⟩
  · ext i
    fin_cases i <;> simp [ksBasis, Matrix.mulVec, dotProduct, Fin.sum_univ_succ] <;> ring
  · ext i
    fin_cases i <;> simp [ksInverse, Matrix.mulVec, dotProduct, Fin.sum_univ_succ] <;> ring
  · have h := rec_closed 12 t
    have h' : 3 * (recAdds 12 t : ℚ) + 12 * 4^t = 12*7^t := by exact_mod_cast h
    unfold averageAdds
    push_cast
    field_simp [show (jobs : ℚ) ≠ 0 by positivity]
    nlinarith only [congrArg (fun a : ℚ => a * jobs) h']


/-- Tensor power of a possibly rectangular transform, keeping the entire tuple of slot indices. -/
def tensorMatrix {I J : Type*} (L : Matrix I J ℤ) (t : ℕ) :
    Matrix (Fin t → I) (Fin t → J) ℤ := fun i j => ∏ a, L (i a) (j a)

private theorem tensor_left_inverse {I J : Type*} [Fintype J] [DecidableEq I]
    (L : Matrix I J ℤ) (D : Matrix J I ℤ) (h : L*D = 1) (t : ℕ) :
    tensorMatrix L t * tensorMatrix D t = 1 := by
  classical
  ext i j
  simp only [Matrix.mul_apply, tensorMatrix, ← prod_mul_distrib]
  rw [← Fintype.prod_sum (fun a b => L (i a) b * D b (j a))]
  change (∏ a, (L*D) (i a) (j a)) = _
  rw [h]
  by_cases e : i = j
  · subst j
    simp
  · obtain ⟨a, ha⟩ : ∃ a, i a ≠ j a := Function.ne_iff.mp e
    rw [Matrix.one_apply_ne e]
    exact prod_eq_zero (mem_univ a) (Matrix.one_apply_ne ha)

/-- The first four core weight forms select the transformed coordinates in reverse order. -/
def coreWeightMap : Matrix (Fin 7) (Fin 4) ℤ := fun i j => ksCore.right.coeff i j

/-- Four selections recover the stored basis from all seven encoded weight forms. -/
def selectWeight : Matrix (Fin 4) (Fin 7) ℤ :=
  fun i j => if j.val = 3-i.val then 1 else 0

/-- Both encodings have explicit left inverses at every depth. Cold byte ratios assume
the same slot width. The extremal packed-nibble sums already require a wider signed slot. -/
theorem weight_basis_slots_and_cold_bytes (t bytes : ℕ) (hb : 0 < bytes) :
    tensorMatrix ksInverse t * tensorMatrix ksBasis t = 1 ∧
    tensorMatrix (ksInverse * selectWeight) t * tensorMatrix (coreWeightMap * ksBasis) t = 1 ∧
    Fintype.card (Fin t → Fin 4) = 4^t ∧ Fintype.card (Fin t → Fin 7) = 7^t ∧
    ((bytes : ℚ)*4^t)/(bytes*4^t) = 1 ∧ ((bytes : ℚ)*7^t)/(bytes*4^t) = (7/4)^t ∧
    [(7/4 : ℚ), (7/4 : ℚ)^2, (7/4 : ℚ)^3] = [1.75,3.0625,5.359375] ∧
    (∀ b c d : ℤ, -8 ≤ b → b ≤ 7 → -8 ≤ c → c ≤ 7 → -8 ≤ d → d ≤ 7 →
      -23 ≤ b-c+d ∧ b-c+d ≤ 22) ∧ (-8-7-8,7-(-8)+7) = (-23,(22 : ℤ)) := by
  have inv := karstadtSchwartz7_conjugated_certificate.2.2.1
  have sel : selectWeight * coreWeightMap = 1 := by
    funext i j
    fin_cases i <;> fin_cases j <;> rfl
  refine ⟨tensor_left_inverse _ _ inv _, tensor_left_inverse _ _ ?_ _, by simp, by simp,
    div_self (by positivity), ?_, by norm_num, by omega, by decide⟩
  · rw [Matrix.mul_assoc, ← Matrix.mul_assoc selectWeight, sel, Matrix.one_mul, inv]
  · rw [div_pow]
    field_simp

/-- Lane issues for aligned classical and fast leaves at independently specified prices. -/
def fastIssues (r a b c p q s d h : ℚ) : ℚ := r*p*q*s/d+(a*p*q+b*q*s+c*p*s)/h

/-- Cubic side threshold from a circuit's actual gate lists. The extra gates charge
any online basis conversions. One scalar addition occupies one lane issue. -/
def issueThreshold (c : Scheme) (volume extra : ℕ) (d : ℚ) : ℚ :=
  d*(c.left.circuit.gates.length+c.right.circuit.gates.length+c.out.circuit.gates.length+extra : ℕ) /
    ((volume : ℚ)-c.left.rows.size)

/-- Exact issue crossover, its cubic reduction and the first aligned winning dot4 sides. -/
theorem one_level_issue_crossover (v r a b c p q s d h T : ℚ)
    (hd : 0 < d) (hh : 0 < h) (hT : 0 < T) (hr : r < v) :
    (fastIssues r a b c p q s d h < v*p*q*s/d ↔
      (a*p*q+b*q*s+c*p*s)/h < (v-r)*p*q*s/d) ∧
    (fastIssues r a b c T T T d h < v*T*T*T/d ↔ d*(a+b+c)/(h*(v-r)) < T) ∧
    (∀ d : ℚ, [issueThreshold strassen 8 0 d, issueThreshold winograd 8 0 d,
      issueThreshold ksCore 8 0 d, issueThreshold ksCore 8 6 d, issueThreshold hopcroftKerr 18 0 d,
      issueThreshold search15 18 0 d] = [d*18,d*15,d*12,d*18,d*43/3,d*41/3]) ∧
    ([(18:ℚ),15,12,18,43/3,41/3].map (4*·)) = [72,60,48,72,172/3,164/3] ∧
    (∀ j : ℕ, (172/3 : ℚ) < 4*j ↔ 15 ≤ j) ∧ (∀ j : ℕ, (164/3 : ℚ) < 4*j ↔ 14 ≤ j) := by
  have first (x y z : ℚ) : fastIssues r a b c x y z d h < v*x*y*z/d ↔
      (a*x*y+b*y*z+c*x*z)/h < (v-r)*x*y*z/d := by
    unfold fastIssues
    rw [← lt_sub_iff_add_lt']
    ring_nf
  refine ⟨first _ _ _, ?_, ?_, by norm_num, ?_, ?_⟩
  · rw [first, div_lt_div_iff₀ hh hd, div_lt_iff₀ (mul_pos hh (sub_pos.mpr hr))]
    have ht := sq_pos_of_pos hT
    constructor <;> intro e
    · apply (mul_lt_mul_iff_left₀ ht).mp
      nlinarith only [e]
    · nlinarith only [mul_lt_mul_of_pos_right e ht]
  · intro scale
    change [scale*18/(8-7), scale*15/(8-7), scale*12/(8-7), scale*18/(8-7),
      scale*43/(18-15), scale*41/(18-15)] = _
    norm_num
  all_goals
    intro j
    rw [div_lt_iff₀ (by norm_num)]
    norm_cast
    omega

/-- Strict two-resource improvement forces both fast resources below classical compute
when cold traffic grows. Times in the examples are converted to nanoseconds. -/
theorem cold_roofline_strict_crossover (v r g d h I β b₀ b₁ T : ℚ)
    (hv : 0 < v) (hr : r < v) (hd : 0 < d) (hh : 0 < h) (hI : 0 < I) (hβ : 0 < β)
    (hb : b₀ ≤ b₁) (ht : 0 < T) :
    (max ((r*T^3/d+g*T^2/h)/I) (b₁*T^2/β) < max (v*T^3/d/I) (b₀*T^2/β) ↔
      max (d*g/(h*(v-r))) (d*I*b₁/(β*v)) < T) ∧
    (60.92 < (4*3*64^2 : ℚ)/806.7 ∧ (4*3*64^2 : ℚ)/806.7 < 60.94 ∧
     44.59 < (64^3 : ℚ)/5878.4 ∧ (64^3 : ℚ)/5878.4 < 44.60) ∧
    (101.54 < (4*(64^2+2*64*128) : ℚ)/806.7 ∧ (4*(64^2+2*64*128) : ℚ)/806.7 < 101.56 ∧
     89.18 < (64^2*128 : ℚ)/5878.4 ∧ (64^2*128 : ℚ)/5878.4 < 89.20) := by
  refine ⟨?_, by norm_num, by norm_num⟩
  have hmem := div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right hb (sq_nonneg T)) hβ.le
  rw [lt_max_iff, or_iff_left (not_lt_of_ge (hmem.trans (le_max_right ..))), max_lt_iff, max_lt_iff,
    div_lt_div_iff_of_pos_right hI]
  constructor <;> rintro ⟨hc, hm⟩
  · constructor
    · apply (div_lt_iff₀ (mul_pos hh (sub_pos.mpr hr))).2
      field_simp at hc
      linarith only [hc]
    · apply (div_lt_iff₀ (mul_pos hβ hv)).2
      field_simp at hm
      linarith only [hm]
  · rw [div_lt_iff₀ (mul_pos hh (sub_pos.mpr hr))] at hc
    rw [div_lt_iff₀ (mul_pos hβ hv)] at hm
    constructor <;> field_simp
    · linarith only [hc]
    · linarith only [hm]

/-- Padded fast issues, including the final partially filled dot instruction. -/
def paddedIssues (m k n r a b c M K N d : ℕ) : ℕ :=
  let p := (M+m-1)/m
  let q := (K+k-1)/k
  let s := (N+n-1)/n
  r*p*s*((q+d-1)/d)+a*p*q+b*q*s+c*p*s

/-- Round the fast/schoolbook ratio to five decimal places using integer arithmetic. -/
def ratio5 (fast base : ℕ) : ℕ := (2*100000*fast+base)/(2*base)

/-- The four F32 projection geometries followed by dense dot4. -/
def prefillRow (M : ℕ) : List ℕ :=
  ([(2560,2560),(2560,512),(10240,320),(320,10240)].map fun (k,n) =>
    ratio5 (paddedIssues 3 3 4 29 23 28 48 M k n 1) (M*n*k)) ++
    [ratio5 (paddedIssues 2 2 2 7 5 5 8 M 2560 2560 4) (M*2560*640)]

/-- Exact padded issue ledgers reported to five places and the mixed dense MAC saving. -/
theorem padded_qfn_prefill_issue_bounds :
    [595,512,2048].map prefillRow =
      [[81539,81940,82075,82752,88996],[81489,81889,82024,82700,88984],
       [81028,81428,81563,82237,88252]] ∧
    ratio5 (595*2560^2-paddedIssues 6 4 6 105 0 0 0 595 2560 2560 1) (595*2560^2) = 26413 := by
  decide +kernel


/-! ## Rank and cold-read obstructions -/

private theorem sparseSliceBarrier {F X J P : Type*} [CommRing F] [IsDomain F]
    [Fintype X] [Fintype J] [Fintype P] [DecidableEq J]
    (u : P → X → F) (w v : X → J → P → F)
    (hs : ∀ r x y, u r x ≠ 0 → u r y ≠ 0 → x = y)
    (hb : ∀ x s t, (∑ r, u r x * w x s r * v x t r) =
      if s = t then 1 else 0) :
    Fintype.card X * Fintype.card J ≤ Fintype.card P := by
  classical
  let L : Matrix (X × J) P F :=
    fun p r => u r p.1 * w p.1 p.2 r
  let D : Matrix P (X × J) F :=
    fun r q => if u r q.1 = 0 then 0 else v q.1 q.2 r
  have h : L * D = 1 := by
    ext ⟨x,s⟩ ⟨y,t⟩
    by_cases e : x = y
    · subst y
      rw [Matrix.mul_apply]
      calc
        _ = ∑ r, u r x * w x s r * v x t r := by
          apply Finset.sum_congr rfl
          intro r _
          by_cases z : u r x = 0 <;> simp [L, D, z]
        _ = _ := by simpa [Matrix.one_apply] using hb x s t
    · rw [Matrix.mul_apply, Matrix.one_apply]
      simp only [Prod.mk.injEq, e, false_and, ite_false]
      apply Finset.sum_eq_zero
      intro r _
      by_cases z : u r x = 0
      · simp [L, D, z]
      · have zy : u r y = 0 := by
          by_contra hny
          exact e (hs r x y z hny)
        simp [L, D, zy]
  simpa [h] using (Matrix.rank_mul_le_left L D).trans L.rank_le_card_width

/-- A single standard input coordinate owns each nonzero row of this factor. -/
def OneSparse {I J T : Type*} [Zero T] (u : I → J → T) : Prop :=
  ∀ r x y, u r x ≠ 0 → u r y ≠ 0 → x = y

/-- A schoolbook product is indexed by its row, inner coordinate and column. -/
def schoolbook [DecidableEq M] [DecidableEq K] [DecidableEq N] [Zero S] [One S] :
    Factors M K N (M × K × N) S :=
  ⟨fun r x => if (r.1,r.2.1) = x then 1 else 0,
   fun r y => if (r.2.1,r.2.2) = y then 1 else 0,
   fun r z => if (r.1,r.2.2) = z then 1 else 0⟩

private theorem schoolbook_sound [Fintype M] [Fintype K] [Fintype N]
    [DecidableEq M] [DecidableEq K] [DecidableEq N] [CommRing S] :
    Brent (schoolbook : Factors M K N _ S) := by
  rintro ⟨i,j⟩ ⟨b,l⟩ ⟨s,t⟩
  by_cases hi : i = s <;> by_cases hj : j = b <;> by_cases hl : l = t <;>
    simp [schoolbook, Fintype.sum_prod_type, delta, Prod.ext_iff, ite_and, mul_ite,
      Finset.sum_ite_irrel, hi, hj, hl, Ne.symm]

private theorem sparse_of_norm {I X : Type*} [Fintype I] [Fintype X]
    (u : I → X → ℤ) (h : rowNorm u ≤ 1) : OneSparse u := by
  classical
  intro r x y hx hy
  by_contra hxy
  have small := (le_sup (f := fun i => mass (u i)) (mem_univ r)).trans h
  have two := sum_le_sum_of_subset (f := fun j => (u r j).natAbs)
    (subset_univ ({x,y} : Finset X))
  simp [hxy] at two
  unfold mass at small
  have ex : (u r x).natAbs ≠ 0 := by simpa using hx
  have ey : (u r y).natAbs ≠ 0 := by simpa using hy
  omega

/-- The disjoint left slices each contain an identity of order n. -/
theorem oneSparse_left_rank_ge_mkn {F : Type*} [CommRing F] [IsDomain F] {m k n r : ℕ}
    (f : Factors (Fin m) (Fin k) (Fin n) (Fin r) F) (h : Brent f) (hs : OneSparse f.U) :
    m*k*n ≤ r ∧ Brent (schoolbook : Factors (Fin m) (Fin k) (Fin n) _ F) ∧
    ∀ u : Fin r → Fin m × Fin k → ℤ, rowNorm u ≤ 1 → OneSparse u := by
  refine ⟨?_, schoolbook_sound, sparse_of_norm⟩
  have bound := sparseSliceBarrier f.U (fun x s r => f.W r (x.1,s))
    (fun x t r => f.V r (x.2,t)) hs (fun x s t => by
      simpa [delta, mul_right_comm, eq_comm] using h x (x.2,t) (x.1,s))
  simpa using bound

private theorem nonzero_rank {F : Type*} [Field F] [Finite K] [Fintype N] (D : Matrix K N F) (h : D ≠ 0) :
    1 ≤ D.rank := by
  let _ := Fintype.ofFinite K
  rw [Matrix.rank_eq_finrank_span_cols, Submodule.one_le_finrank_iff]
  intro e
  apply h
  ext i j
  have hz : D.col j ∈ Submodule.span F (Set.range D.col) := Submodule.subset_span (Set.mem_range_self j : D.col j ∈ Set.range D.col)
  rw [e, Submodule.mem_bot] at hz
  exact congrFun hz i

/-- Restriction to a single stored coordinate. Its owned products have a linear
decoder, and varying all activation rows must cover every product by the basis matrix. -/
def CoversSlice {F J : Type*} [Field F] [Fintype K] (D : Matrix K N F)
    (decoder : (J → F) →ₗ[F] Matrix M N F) : Prop :=
  ∀ A : Matrix M K F, A*D ∈ LinearMap.range decoder

private theorem slice_rank {F J : Type*} [Field F] [Fintype M] [Fintype K] [Fintype N] [Fintype J]
    (D : Matrix K N F) (decoder : (J → F) →ₗ[F] Matrix M N F) (h : CoversSlice D decoder) :
    Fintype.card M * D.rank ≤ Fintype.card J := by
  classical
  let V := D.transpose.mulVecLin.range
  let embed : (M → V) →ₗ[F] decoder.range :=
    { toFun := fun x => ⟨fun i => (x i).val, by
        choose row hr using fun i => (x i).property
        have eq : Matrix.of (fun i => (x i).val) = Matrix.of row * D := by
          ext i j
          simpa [Matrix.mul_apply, Matrix.mulVecLin_apply, Matrix.mulVec, Matrix.vecMul, dotProduct, mul_comm] using
            (congrFun (hr i) j).symm
        change Matrix.of (fun i => (x i).val) ∈ decoder.range
        rw [eq]
        exact h row⟩
      map_add' := fun _ _ => rfl
      map_smul' := fun _ _ => rfl }
  have inj : Function.Injective embed := by
    intro x y e
    funext i
    exact Subtype.ext (congrArg (fun z : decoder.range => z.val i) e)
  have b := (LinearMap.finrank_le_finrank_of_injective inj).trans decoder.finrank_range_le
  have dim : Module.finrank F V = D.rank := D.rank_transpose
  simpa [Module.finrank_pi_fintype, Module.finrank_pi, dim] using b

/-- Reshape each column of the inverse basis as a two-by-two weight matrix. -/
def ksSlice (s : Fin 4) : Matrix (Fin 2) (Fin 2) ℚ :=
  fun i j => (ksInverse ⟨2*i.val+j.val, by omega⟩ s : ℤ)

private theorem ks_ranks :
    (ksSlice 0).rank = 1 ∧ (ksSlice 1).rank = 2 ∧ (ksSlice 2).rank = 1 ∧ (ksSlice 3).rank = 1 := by
  have rankOne (s : Fin 4) (w v : Fin 2 → ℚ) (h : ksSlice s = Matrix.vecMulVec w v)
      (nz : ksSlice s ≠ 0) : (ksSlice s).rank = 1 :=
    le_antisymm (h ▸ Matrix.rank_vecMulVec_le w v) (nonzero_rank _ nz)
  refine ⟨rankOne 0 ![1,0] ![1,0] ?_ ?_, Matrix.rank_of_det_ne_zero ?_,
    rankOne 2 ![-1,1] ![0,1] ?_ ?_, rankOne 3 ![0,1] ![1,1] ?_ ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;> decide +kernel
  · intro h
    exact (by decide : (1 : ℚ) ≠ 0) (congrArg (fun A : Matrix (Fin 2) (Fin 2) ℚ => A 0 0) h)
  · norm_num [Matrix.det_fin_two, ksSlice, ksInverse]
  · ext i j
    fin_cases i <;> fin_cases j <;> decide +kernel
  · intro h
    exact (by decide : (-1 : ℚ) ≠ 0) (congrArg (fun A : Matrix (Fin 2) (Fin 2) ℚ => A 0 1) h)
  · ext i j
    fin_cases i <;> fin_cases j <;> decide +kernel
  · intro h
    exact (by decide : (1 : ℚ) ≠ 0) (congrArg (fun A : Matrix (Fin 2) (Fin 2) ℚ => A 1 0) h)

private theorem owner_rank {F : Type*} [Field F] {m k n r d : ℕ}
    (D : Fin d → Matrix (Fin k) (Fin n) F) (owner : Fin r → Fin d)
    (dec : ∀ s, ({p // owner p = s} → F) →ₗ[F] Matrix (Fin m) (Fin n) F)
    (covers : ∀ s, CoversSlice (D s) (dec s)) : m * (∑ s, (D s).rank) ≤ r := by
  rw [mul_sum]
  have h := sum_le_sum (s := univ) fun s _ => slice_rank (D s) (dec s) (covers s)
  simpa [← Fintype.card_sigma, Fintype.card_congr (Equiv.sigmaFiberEquiv owner)] using h

/-- Standard right sparsity and the stronger bound in a stored basis. Only nonzero
basis elements and coverage of each owned slice are needed for the latter bound. -/
theorem oneSparse_right_and_precomputed_basis_barrier {T F : Type*} [CommRing T] [IsDomain T]
    [Field F] {m k n r : ℕ} (f : Factors (Fin m) (Fin k) (Fin n) (Fin r) T)
    (D : Fin (k*n) → Matrix (Fin k) (Fin n) F) (nz : ∀ s, D s ≠ 0)
    (owner : Fin r → Fin (k*n))
    (dec : ∀ s, ({p // owner p = s} → F) →ₗ[F] Matrix (Fin m) (Fin n) F)
    (covers : ∀ s, CoversSlice (D s) (dec s)) :
    (Brent f → OneSparse f.V → m*k*n ≤ r) ∧
    m * (∑ s, (D s).rank) ≤ r ∧ m*k*n ≤ m * ∑ s, (D s).rank ∧
    2 * (∑ s, (ksSlice s).rank) = 10 ∧
    ∀ (own : Fin r → Fin 4) (decoder : ∀ s, ({p // own p = s} → ℚ) →ₗ[ℚ] Matrix (Fin 2) (Fin 2) ℚ),
      (∀ s, CoversSlice (ksSlice s) (decoder s)) → 10 ≤ r := by
  classical
  have ten : 2 * (∑ s, (ksSlice s).rank) = 10 := by
    obtain ⟨a,b,c,d⟩ := ks_ranks
    simp [Fin.sum_univ_succ, a,b,c,d]
  refine ⟨?_, owner_rank D owner dec covers, ?_, ten, ?_⟩
  · intro h hs
    have bound := sparseSliceBarrier f.V (fun y s p => f.W p (s,y.2))
      (fun y t p => f.U p (t,y.1)) hs (fun y s t => by
        simpa [delta, eq_comm, mul_comm, mul_left_comm, mul_assoc] using h (t,y.1) y (s,y.2))
    simpa [mul_comm, mul_left_comm, mul_assoc] using bound
  · rw [mul_assoc]
    apply Nat.mul_le_mul_left
    simpa using (sum_le_sum (s := univ) fun s _ => nonzero_rank (D s) (nz s))
  · intro own decoder hc
    exact ten ▸ owner_rank ksSlice own decoder hc

/-- Each individual raw read must distinguish a change in that weight at a dense query. -/
def RawReads {F : Type*} [Field F] [Fintype K] (query : K → F) (B : Matrix K N F)
    (reads : Finset (K × N)) : Prop :=
  ∀ B' : Matrix K N F, (∀ p ∈ reads, B' p.1 p.2 = B p.1 p.2) → B'.vecMul query = B.vecMul query

/-- Replace one weight row by the column sums. -/
def sumLayout {F : Type*} [AddCommGroup F] [Fintype K] [DecidableEq K] (first : K)
    (B : Matrix K N F) : Matrix K N F :=
  fun i j => if i = first then ∑ k, B k j else B i j

/-- Recover the overwritten row by subtracting all the retained entries. -/
def undoSumLayout {F : Type*} [AddCommGroup F] [Fintype K] [DecidableEq K] (first : K)
    (B : Matrix K N F) : Matrix K N F :=
  fun i j => if i = first then B first j - ∑ k ∈ univ.erase first, B k j else B i j

/-- The linear operator sending query rows to their projections by a weight matrix. -/
noncomputable def weightFlatten {F : Type*} [Field F] [Fintype K] [DecidableEq K] :
    Matrix K N F ≃ₗ[F] ((K → F) →ₗ[F] N → F) :=
  (Matrix.transposeLinearEquiv K N F F).trans Matrix.toLin'

/-- GEMV attains its weight-flattening lower bound. Cold raw reads cover every
coordinate on a dense query. A column-sum layout can answer the all-ones query directly. -/
theorem decode_rank_and_raw_read_floor {F : Type*} [Field F] {k n r : ℕ}
    (f : Factors (Fin 1) (Fin k) (Fin n) (Fin r) F) (hf : Brent f)
    (a : Fin k → F) (ha : ∀ j, a j ≠ 0) (B : Matrix (Fin k) (Fin n) F)
    (reads : Finset (Fin k × Fin n)) (ht : RawReads a B reads) (bytes β : ℚ) :
    k*n ≤ r ∧ Brent (schoolbook : Factors (Fin 1) (Fin k) (Fin n) _ F) ∧
    reads = univ ∧ (reads.card : ℚ)*bytes/β = (k*n : ℕ)*bytes/β ∧
    (B.vecMul (fun _ => 1) = fun j => ∑ i, B i j) ∧
    Function.Injective (weightFlatten (K := Fin k) (N := Fin n) (F := F)) ∧
    Module.finrank F (weightFlatten (K := Fin k) (N := Fin n) (F := F)).toLinearMap.range = k*n ∧
    ∀ first : Fin k, undoSumLayout first (sumLayout first B) = B ∧
      (sumLayout first B) first = B.vecMul (fun _ => 1) := by
  classical
  let enc : (Fin k × Fin n → F) →ₗ[F] (Fin r → F) :=
    { toFun := fun v r => ∑ y, f.V r y * v y
      map_add' := fun x y => by ext; simp [mul_add, sum_add_distrib]
      map_smul' := fun s x => by ext; simp [mul_comm, mul_assoc, mul_sum] }
  have hinj : Function.Injective enc := by
    intro x y e
    have same (v : Fin k × Fin n → F) (j : Fin k) (l : Fin n) :
        (∑ p, f.W p (0,l) * (f.U p (0,j) * enc v p)) = v (j,l) := by
      have h := contract f hf (LinearMap.mul F F) (fun a => if a = (0,j) then 1 else 0) v (0,l)
      simpa [execute, enc, smul_eq_mul, mul_ite, ite_mul, mul_sum] using h
    funext p
    rw [← same x p.1 p.2, ← same y p.1 p.2, e]
  have full : reads = univ := by
    apply eq_univ_of_forall
    rintro ⟨i,j⟩
    by_contra miss
    let B' : Matrix (Fin k) (Fin n) F := fun s t => B s t + if (s,t) = (i,j) then 1 else 0
    have he := congrFun (ht B' (fun p hp => by
      have ne : p ≠ (i,j) := fun e => miss (e ▸ hp)
      change B p.1 p.2 + (if p = (i,j) then 1 else 0) = _
      simp only [ne, ↓reduceIte, add_zero])) j
    simp [Matrix.vecMul, dotProduct, B', mul_add, sum_add_distrib, mul_ite] at he
    exact ha i he
  refine ⟨by simpa [Module.finrank_pi] using LinearMap.finrank_le_finrank_of_injective hinj,
    schoolbook_sound, full, by simp [full], ?_, weightFlatten.injective, ?_, ?_⟩
  · ext j
    simp [Matrix.vecMul, dotProduct]
  · rw [LinearMap.finrank_range_of_inj weightFlatten.injective, Module.finrank_matrix]
    simp
  · intro first
    constructor
    · ext i j
      by_cases e : i = first
      · subst i
        have keep (i : Fin k) (hi : i ∈ univ.erase first) : sumLayout first B i j = B i j := by
          simp [sumLayout, (mem_erase.mp hi).1]
        simp only [undoSumLayout, ↓reduceIte, sum_congr rfl keep]
        simp only [sumLayout, ↓reduceIte]
        exact sub_eq_iff_eq_add.mpr (by rw [add_comm, sum_erase_add _ _ (mem_univ first)])
      · simp [undoSumLayout, sumLayout, e]
    · ext j
      simp [sumLayout, Matrix.vecMul, dotProduct]

/-- At any exponent below three, division by the positive power and inversion of the
remaining real power give a strict crossover. At the boundary the two costs tie. -/
theorem galactic_nine_fourths_crossover (c n ω : ℝ) (hc : 0 < c) (hn : 0 < n) (hω : ω < 3) :
    (c*n^ω < n^3 ↔ c^(1/(3-ω)) < n) ∧
    c^(1/(3-(9/4 : ℝ))) = c^(4/3 : ℝ) ∧
    ((10 : ℝ)^6)^(4/3 : ℝ) = 10^8 ∧ ((10 : ℝ)^12)^(4/3 : ℝ) = 10^16 := by
  refine ⟨?_, by norm_num, ?_, ?_⟩
  · rw [← Real.rpow_natCast, ← lt_div_iff₀ (Real.rpow_pos_of_pos hn _),
      ← Real.rpow_sub hn, one_div, Real.rpow_inv_lt_iff_of_pos hc.le hn.le (sub_pos.mpr hω)]
    norm_num
  · rw [← Real.rpow_natCast, ← Real.rpow_mul (by norm_num)]
    norm_num
  · rw [← Real.rpow_natCast, ← Real.rpow_mul (by norm_num)]
    norm_num

/-! ## Ordered floating-point programs -/

/-- Winograd's shared wires, parameterized by the three primitive operations. -/
def winogradProgram {A : Type*} (add sub mul : A → A → A) (a b : Fin 4 → A) : Fin 4 → A :=
  let s₁ := add (a 2) (a 3)
  let s₂ := sub s₁ (a 0)
  let s₃ := sub (a 0) (a 2)
  let s₄ := sub (a 1) s₂
  let t₁ := sub (b 1) (b 0)
  let t₂ := sub (b 3) t₁
  let t₃ := sub (b 3) (b 1)
  let t₄ := sub t₂ (b 2)
  let p₁ := mul (a 0) (b 0)
  let p₂ := mul (a 1) (b 2)
  let p₃ := mul s₄ (b 3)
  let p₄ := mul (a 3) t₄
  let p₅ := mul s₁ t₁
  let p₆ := mul s₂ t₂
  let p₇ := mul s₃ t₃
  let u := add p₁ p₆
  let v := add u p₇
  let w := add u p₅
  ![add p₁ p₂, add w p₃, sub v p₄, add v p₅]

open MoEPrefetchAndExactSuperaccumulators (roundBinary32)

/-- Eight ascending fused partitions and their ordered binary32 fold. -/
def fixedKDot (k : ℕ) (a b : ℕ → ℚ) : ℚ :=
  let partition (p : ℕ) :=
    let lo := p*k/8
    let hi := (p+1)*k/8
    (List.range (hi-lo)).foldl (fun s j => roundBinary32 (s+a (lo+j)*b (lo+j))) 0
  (List.range 7).foldl (fun s p => roundBinary32 (s+partition (p+1))) (partition 0)

/-- The two binary32 words occurring at output in the witness. -/
def witnessWord (x : ℚ) : Option ℕ :=
  if x = 0 then some 0 else if x = 1 then some 0x3f800000 else none

/-- The tie at two to the twenty-fourth separates the four fixed-K outputs from Winograd's. -/
theorem winograd_binary32_fixedK_counterexample :
    let a : Fin 4 → ℚ := ![0,0,1,2^24]
    let b : Fin 4 → ℚ := ![0,1,0,0]
    let ord := (List.range 4).map fun z => witnessWord (fixedKDot 2
      (fun j => a (Fin.ofNat 4 (z/2*2+j))) (fun j => b (Fin.ofNat 4 (2*j+z%2))))
    let fast := winogradProgram (fun x y => roundBinary32 (x+y)) (fun x y => roundBinary32 (x-y))
      (fun x y => roundBinary32 (x*y)) a b
    ord = [some 0,some 0,some 0,some 0x3f800000] ∧
    (List.ofFn (fun z => witnessWord (fast z))) = [some 0,some 0,some 0x3f800000,some 0x3f800000] ∧
    roundBinary32 (1+2^24) = 2^24 := by decide +kernel

/-- Ordered scalar expression obtained by unfolding uses of a shared wire. -/
inductive Expr where
  | left (i : Fin 4)
  | right (i : Fin 4)
  | add (x y : Expr)
  | sub (x y : Expr)
  | mul (x y : Expr)

/-- Evaluate the expression with a signed local relative error at each primitive. -/
noncomputable def Expr.eval (a b : Fin 4 → ℝ) (δ : Expr → ℝ) : Expr → ℝ
  | .left i => a i
  | .right i => b i
  | .add x y => (x.eval a b δ + y.eval a b δ) * (1+δ (.add x y))
  | .sub x y => (x.eval a b δ - y.eval a b δ) * (1+δ (.sub x y))
  | .mul x y => (x.eval a b δ * y.eval a b δ) * (1+δ (.mul x y))

/-- Unsigned sum of path weights, including the two input bounds. -/
noncomputable def Expr.weight (A B : ℝ) : Expr → ℝ
  | .left _ => A
  | .right _ => B
  | .add x y | .sub x y => x.weight A B + y.weight A B
  | .mul x y => x.weight A B * y.weight A B

/-- Maximum number of local rounding factors on a monomial path. -/
def Expr.depth : Expr → ℕ
  | .left _ | .right _ => 0
  | .add x y | .sub x y => max x.depth y.depth + 1
  | .mul x y => x.depth + y.depth + 1

/-- The exact output and its absolute perturbation budgets at a wire. -/
private structure Budget (x y H G : ℝ) : Prop where
  exact_le : |x| ≤ H
  error_le : |y-x| ≤ H*(G-1)

private theorem absolute_le {x y H G : ℝ} (h : Budget x y H G) : |y| ≤ H*G := by
  have h' := abs_add_le (y-x) x
  rw [sub_add_cancel] at h'
  linarith [h.exact_le, h.error_le]

private theorem widen {x y H G D : ℝ} (h : Budget x y H G) (hd : G ≤ D) : Budget x y H D :=
  ⟨h.exact_le, h.error_le.trans (mul_le_mul_of_nonneg_left (by linarith) ((abs_nonneg _).trans h.exact_le))⟩

private theorem rounded {x y H G u δ : ℝ} (h : Budget x y H G) (he : |δ| ≤ u) :
    Budget x (y*(1+δ)) H (G*(1+u)) := by
  refine ⟨h.exact_le, ?_⟩
  rw [show y*(1+δ)-x = (y-x)+y*δ by ring]
  apply (abs_add_le ..).trans
  rw [abs_mul]
  nlinarith only [h.error_le, mul_le_mul (absolute_le h) he (abs_nonneg _) ((abs_nonneg _).trans (absolute_le h))]

private theorem plus_budget {x y x' y' H J G : ℝ} (h : Budget x y H G) (k : Budget x' y' J G) :
    Budget (x+x') (y+y') (H+J) G := by
  refine ⟨(abs_add_le ..).trans (add_le_add h.exact_le k.exact_le), ?_⟩
  rw [show y+y'-(x+x') = (y-x)+(y'-x') by ring, add_mul]
  exact (abs_add_le ..).trans (add_le_add h.error_le k.error_le)

private theorem times_budget {x y x' y' H J G D : ℝ} (h : Budget x y H G) (k : Budget x' y' J D)
    (hg : 1 ≤ G) : Budget (x*x') (y*y') (H*J) (G*D) := by
  have hH := (abs_nonneg _).trans h.exact_le
  refine ⟨by rw [abs_mul]; exact mul_le_mul h.exact_le k.exact_le (abs_nonneg _) hH, ?_⟩
  rw [show y*y'-x*x' = (y-x)*y' + x*(y'-x') by ring]
  apply (abs_add_le ..).trans
  simp only [abs_mul]
  nlinarith only [mul_le_mul h.error_le (absolute_le k) (abs_nonneg _) (mul_nonneg hH (sub_nonneg.mpr hg)),
    mul_le_mul h.exact_le k.error_le (abs_nonneg _) hH]

private theorem expr_budget (a b : Fin 4 → ℝ) {A B u : ℝ} (ha : ∀ i, |a i| ≤ A)
    (hb : ∀ i, |b i| ≤ B) (hu : 0 ≤ u) (δ : Expr → ℝ) (hd : ∀ e, |δ e| ≤ u) (e : Expr) :
    Budget (e.eval a b 0) (e.eval a b δ) (e.weight A B) ((1+u)^e.depth) := by
  have h₁ : 1 ≤ 1+u := by linarith
  induction e with
  | left i => exact ⟨ha i, by simp [Expr.eval, Expr.depth]⟩
  | right i => exact ⟨hb i, by simp [Expr.eval, Expr.depth]⟩
  | add l r il ir =>
    simpa [Expr.eval, Expr.weight, Expr.depth, pow_succ] using rounded
      (plus_budget (widen il (pow_le_pow_right₀ h₁ (le_max_left l.depth r.depth)))
        (widen ir (pow_le_pow_right₀ h₁ (le_max_right l.depth r.depth)))) (hd (.add l r))
  | sub l r il ir =>
    have neg : Budget (-(r.eval a b 0)) (-(r.eval a b δ)) (r.weight A B) ((1+u)^r.depth) :=
      ⟨by simpa using ir.exact_le, by
        have diff (v w : ℝ) : |-v - -w| = |v-w| := by rw [show -v - -w = -(v-w) by ring, abs_neg]
        rw [diff]
        exact ir.error_le⟩
    simpa [Expr.eval, Expr.weight, Expr.depth, pow_succ, sub_eq_add_neg] using rounded
      (plus_budget (widen il (pow_le_pow_right₀ h₁ (le_max_left l.depth r.depth)))
        (widen neg (pow_le_pow_right₀ h₁ (le_max_right l.depth r.depth)))) (hd (.sub l r))
  | mul l r il ir =>
    simpa [Expr.eval, Expr.weight, Expr.depth, pow_succ, pow_add] using
      rounded (times_budget il ir (one_le_pow₀ h₁)) (hd (.mul l r))

/-- Output-specific forward error of the scalar Winograd DAG under relative rounding.
The two input bounds may in particular be their respective maximum absolute entries. -/
theorem winograd_forward_error_path_bound (a b : Fin 4 → ℝ) {A B : ℝ}
    (ha : ∀ i, |a i| ≤ A) (hb : ∀ i, |b i| ≤ B)
    (δ : Expr → ℝ) (hd : ∀ e, |δ e| ≤ (2:ℝ)^(-24 : ℤ)) (z : Fin 4) :
    let e := winogradProgram Expr.add Expr.sub Expr.mul Expr.left Expr.right z
    let H : Fin 4 → ℝ := ![2,18,18,18]
    let D : Fin 4 → ℕ := ![2,8,8,8]
    let exactC := a (Fin.ofNat 4 (z.val/2*2)) * b (Fin.ofNat 4 (z.val%2)) +
      a (Fin.ofNat 4 (z.val/2*2+1)) * b (Fin.ofNat 4 (2+z.val%2))
    e.depth = D z ∧ e.weight A B = H z*A*B ∧
    |e.eval a b δ - exactC| ≤ H z*((1+(2:ℝ)^(-24 : ℤ))^(D z)-1)*A*B := by
  intro e H D exactC
  have depth : e.depth = D z := by fin_cases z <;> rfl
  have weight : e.weight A B = H z*A*B := by
    fin_cases z <;> simp [e, H, winogradProgram, Expr.weight] <;> ring
  have exactVal : e.eval a b 0 = exactC := by
    fin_cases z <;> simp [e, exactC, winogradProgram, Expr.eval, Fin.ofNat] <;> ring
  have bound := (expr_budget a b ha hb (by positivity) δ hd e).error_le
  rw [depth, weight, exactVal] at bound
  exact ⟨depth, weight, by linarith only [bound]⟩

end MLResearch.PracticalFastMatmulAndMI50GEMM

