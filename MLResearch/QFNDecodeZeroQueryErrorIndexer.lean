/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.QFNPerPoolExactScreenAndJointReLU
import Mathlib.Algebra.Order.Round

/-! # Decode screening with a resident query and one shared key residual -/

namespace MLResearch.QFNDecodeZeroQueryErrorIndexer

open Finset
open scoped InnerProductSpace
open QFNPerPoolExactScreenAndJointReLU (Mask best precedes)
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable section

/-! ## A. Quantization, exact accumulation and native refinement -/

/-- Largest coordinate magnitude in a nonempty row. -/
def peak {d : ℕ} (x : Fin (d+1) → ℝ) : ℝ := univ.sup' univ_nonempty (fun i => |x i|)

/-- Nearest signed code. A zero scale represents the all-zero row. -/
def code (s x : ℝ) : ℤ := round (x / s)

/-- Real residual after decoding one signed code. -/
def err (s x : ℝ) : ℝ := x - s * code s x

private theorem le_peak {d : ℕ} (x : Fin (d+1) → ℝ) (i) : |x i| ≤ peak x :=
  le_sup' (fun j => |x j|) (mem_univ i)

/-- Peak scaling needs no clipping and leaves at most half a step, including at zero. -/
theorem nearest_byte {s x : ℝ} (hs : 0 ≤ s) (hx : |x| ≤ 127*s) :
    |code s x| ≤ 127 ∧ |err s x| ≤ s/2 := by
  rcases hs.eq_or_lt with h | h
  · subst s
    have hz : x = 0 := abs_eq_zero.mp (le_antisymm (by simpa using hx) (abs_nonneg _))
    simp [hz, code, err]
  have ha : |x / s| ≤ 127 := by rwa [abs_div, abs_of_pos h, div_le_iff₀ h]
  have hb := abs_sub_round (x/s)
  have hc : |((code s x : ℤ) : ℝ)| < 128 := by
    change |((round (x/s) : ℤ) : ℝ)| < 128
    rw [abs_lt] at *
    have a := abs_le.mp ha
    have b := abs_le.mp hb
    constructor <;> linarith [a.1, a.2, b.1, b.2]
  have hi : |code s x| < 128 := by exact_mod_cast hc
  refine ⟨by omega, ?_⟩
  rw [err, show x - s * code s x = s * (x/s - code s x) by field_simp,
    abs_mul, abs_of_pos h]
  change s * |x / s - ↑(round (x / s))| ≤ _
  linarith [mul_le_mul_of_nonneg_left hb h.le]

/-- Both slices use signed bytes and exactly reconstruct the input with the final residual. -/
theorem two_slice_decode {d : ℕ} (x : Fin (d+1) → ℝ) :
    let s := peak x / 127
    let e := fun i => err s (x i)
    let t := peak e / 127
    ∀ i, |code s (x i)| ≤ 127 ∧ |code t (e i)| ≤ 127 ∧
      x i = s*code s (x i) + t*code t (e i) + err t (e i) := by
  intro s e t i
  have h (v : Fin (d+1) → ℝ) : 0 ≤ peak v := (abs_nonneg _).trans (le_peak v i)
  have first := nearest_byte (s := s) (by dsimp [s]; positivity [h x])
    (x := x i) (by dsimp [s]; linarith [le_peak x i])
  have second := nearest_byte (s := t) (by dsimp [t]; positivity [h e])
    (x := e i) (by dsimp [t]; linarith [le_peak e i])
  exact ⟨first.1, second.1, by dsimp [err, e]; ring⟩

/-- The second peak and every final coordinate contract relative to the first half-step. -/
theorem peak_contraction {d : ℕ} (x : Fin (d+1) → ℝ) :
    let s := peak x / 127
    let e := fun i => err s (x i)
    let t := peak e / 127
    t ≤ s/254 ∧ ∀ i, |err t (e i)| ≤ t/2 ∧ t/2 ≤ (s/2)/254 := by
  intro s e t
  have h (v : Fin (d+1) → ℝ) : 0 ≤ peak v := (abs_nonneg _).trans (le_peak v 0)
  have half (i) : |e i| ≤ s/2 := (nearest_byte (s := s) (by dsimp [s]; positivity [h x])
    (by dsimp [s]; linarith [le_peak x i])).2
  have cap : peak e ≤ s/2 := sup'_le _ _ fun i _ => half i
  have ht : t ≤ s/254 := by dsimp [t]; linarith
  refine ⟨ht, fun i => ⟨?_, by linarith⟩⟩
  exact (nearest_byte (s := t) (by dsimp [t]; positivity [h e])
    (by dsimp [t]; linarith [le_peak e i])).2

/-- Converting the sharp coordinate budget to L2 gives sqrt(d) times s/508. -/
theorem euclidean_budget {d : ℕ} (e : EuclideanSpace ℝ (Fin d)) (s : ℝ) (hs : 0 ≤ s)
    (he : ∀ i, |e i| ≤ (s/2)/254) :
    ‖e‖ ≤ √(d : ℝ) * s/508 ∧ √(d : ℝ) * s/508 ≤ (√(d : ℝ)/2)*s/127 := by
  have sq : ‖e‖^2 ≤ (d : ℝ)*(s/508)^2 := by
    rw [EuclideanSpace.real_norm_sq_eq]
    calc
      _ ≤ ∑ _i : Fin d, (s/508)^2 := by
        apply sum_le_sum
        intro i _
        simpa only [sq_abs] using
          (sq_le_sq₀ (abs_nonneg (e i)) (by positivity : 0 ≤ s/508)).2 (by linarith [he i])
      _ = _ := by simp
  have hsq := Real.sq_sqrt (Nat.cast_nonneg d : 0 ≤ (d : ℝ))
  have hh : (√(d : ℝ)*s/508)^2 = d*(s/508)^2 := by ring_nf; rw [hsq]; ring
  exact ⟨(sq_le_sq₀ (norm_nonneg _) (by positivity)).mp (hh ▸ sq),
    by nlinarith [mul_nonneg (Real.sqrt_nonneg (d : ℝ)) hs]⟩

/-- The proxy is exactly the sum of two scaled integer dots in real arithmetic. -/
theorem two_dot_error (q k a b c : E) (s t z : ℝ) :
    |⟪q,k⟫_ℝ - (s*z*⟪a,c⟫_ℝ + t*z*⟪b,c⟫_ℝ)| ≤
      ‖q‖*‖k-z • c‖ + ‖q-(s • a + t • b)‖*‖z • c‖ := by
  convert QFNPerPoolExactScreenAndJointReLU.bilinear_true_query q k (s • a + t • b) (z • c)
    using 2
  simp [inner_add_left, real_inner_smul_left, real_inner_smul_right]
  ring

/-- Each slice, including every partial sum, fits signed int32 and the exact binary32 integer range. -/
theorem both_accumulators (a b k : Fin 128 → ℤ) (s : Finset (Fin 128))
    (ha : ∀ i, |a i| ≤ 127) (hb : ∀ i, |b i| ≤ 127) (hk : ∀ i, |k i| ≤ 127) :
    |∑ i ∈ s, a i*k i| ≤ 2064512 ∧ |∑ i ∈ s, b i*k i| ≤ 2064512 ∧
    (2064512 : ℤ) = 128*127^2 ∧ (2064512 : ℤ) < 2^24 ∧ (2064512 : ℤ) < 2^31 :=
  ⟨(QFNPerPoolExactScreenAndJointReLU.int32_partial_dots a k s 127 ha hk).1,
   (QFNPerPoolExactScreenAndJointReLU.int32_partial_dots b k s 127 hb hk).1,
   by norm_num, by norm_num, by norm_num⟩

/-- A native cut on unresolved IDs recovers the reference and its exact score-word payload. -/
theorem refine_words (u inside outside ref picked : Finset ℕ) (s : ℕ → ℝ) (word : ℕ → UInt32)
    (hr : ref ⊆ u) (hp : picked ⊆ u) (hi : inside ⊆ ref) (hip : inside ⊆ picked)
    (ho : Disjoint outside ref) (hop : Disjoint outside picked) (size : picked.card = ref.card)
    (rc : ∀ i ∈ ref, ∀ j ∈ u, j ∉ ref → precedes s i j)
    (ac : ∀ i ∈ picked \ (inside ∪ outside), ∀ j ∈ u \ (inside ∪ outside ∪ picked),
      precedes s i j) :
    picked = ref ∧ picked.image (fun i => (i,word i)) = ref.image (fun i => (i,word i)) := by
  have e := QFNPerPoolExactScreenAndJointReLU.recover_ambiguous u inside outside ref picked s
    hr hp hi hip ho hop size rc ac
  exact ⟨e, e ▸ rfl⟩

/-! ## B. Matched error terms and the four-head support function -/

/-- At matched query and key contributions the single-sided budget is exactly half. -/
theorem matched_half (q ek eq k : ℝ) (hm : q*ek = eq*k) :
    q*ek = (q*ek + eq*k)/2 := by linarith

/-- A certified 127-fold measured residual reduction suffices for the 64/127 fraction. -/
theorem matched_two_slice (q ek e₁ e₂ k : ℝ) (hk : 0 ≤ k) (hm : q*ek = e₁*k)
    (he : e₂ ≤ e₁/127) : q*ek + e₂*k ≤ (64/127)*(q*ek + e₁*k) := by
  linarith [mul_le_mul_of_nonneg_right he hk]

/-- A residual crest at most two turns the peak half-step bound into a measured L2 contraction. -/
theorem crest_sufficient (dimRoot peak₁ norm₁ norm₂ : ℝ)
    (hcrest : dimRoot*peak₁ ≤ 2*norm₁) (hstep : norm₂ ≤ dimRoot*peak₁/254) :
    norm₂ ≤ norm₁/127 := by linarith

/-- Exact extrema of the sixteen subset certificates enclose the ReLU sum for any query proxy.
Choosing u=q gives the single-sided envelope. Choosing the two-slice decode charges its residual. -/
theorem joint_sixteen (q u : Fin 4 → E) (k v : E) :
    let c := fun s : Mask => ∑ i ∈ s, ⟪u i,v⟫_ℝ
    let r := fun s : Mask => ‖∑ i ∈ s, q i‖*‖k-v‖ + ‖∑ i ∈ s, (q i-u i)‖*‖v‖
    let score := ∑ i, max 0 ⟪q i,k⟫_ℝ
    best (fun s => c s-r s) ≤ score ∧ score ≤ best (fun s => c s+r s) := by
  intro c r score
  have hh (s : Mask) : |(∑ i ∈ s, ⟪q i,k⟫_ℝ)-c s| ≤ r s := by
    simpa only [c, r, sum_sub_distrib, sum_inner] using
      QFNPerPoolExactScreenAndJointReLU.bilinear_true_query (∑ i ∈ s, q i) k (∑ i ∈ s, u i) v
  have mono (a b : Mask → ℝ) (hab : ∀ s, a s ≤ b s) : best a ≤ best b :=
    sup'_le _ _ fun s _ => (hab s).trans (le_sup' b (mem_univ s))
  dsimp only [score]
  rw [QFNPerPoolExactScreenAndJointReLU.relu_subset_max]
  constructor <;> apply mono <;> intro s <;> obtain ⟨hl,hu⟩ := abs_le.mp (hh s) <;> linarith

/-- Expanding the Gram matrix gives four diagonal and twelve equal off-diagonal terms. -/
theorem equicorrelated_norm (q : Fin 4 → E) (n ρ : ℝ) (hn : ∀ i, ‖q i‖ = n)
    (hc : ∀ i j, i ≠ j → ⟪q i,q j⟫_ℝ = ρ*n^2) :
    ‖∑ i, q i‖ = n*√(4+12*ρ) := by
  have gram (i j : Fin 4) : ⟪q i,q j⟫_ℝ = if i=j then n^2 else ρ*n^2 := by
    split_ifs with h
    · subst j; rw [real_inner_self_eq_norm_sq, hn]
    · exact hc i j h
  have sq : ‖∑ i, q i‖^2 = n^2*(4+12*ρ) := by
    rw [← real_inner_self_eq_norm_sq, sum_inner]
    simp only [Fin.sum_univ_four, inner_add_right, gram]
    norm_num
    ring
  have hpos : 0 ≤ n := (hn 0) ▸ norm_nonneg (q 0)
  rw [← Real.sqrt_sq (norm_nonneg (∑ i, q i)), sq, Real.sqrt_mul (sq_nonneg n),
    Real.sqrt_sq hpos]

/-- Full-mask gains include orthogonality, perfect correlation and simplex cancellation. -/
theorem correlation_endpoints :
    Real.sqrt (4+12*(0:ℝ)) = 2 ∧ Real.sqrt (4+12*(1:ℝ)) = 4 ∧
    Real.sqrt (4+12*(-1/3:ℝ)) = 0 := by norm_num

/-- Four orthogonal, matched heads have four times the single-sided full-mask radius
in the independent two-sided baseline. The resident norm table has sixteen FP32 entries. -/
theorem orthogonal_combined (q : Fin 4 → E) (n e : ℝ) (hn : ∀ i, ‖q i‖ = n)
    (ho : ∀ i j, i ≠ j → ⟪q i,q j⟫_ℝ = 0) :
    2*(∑ i, ‖q i‖)*e = 4*‖∑ i, q i‖*e ∧ Fintype.card Mask * 4 = 64 := by
  obtain ⟨a,b⟩ := QFNPerPoolExactScreenAndJointReLU.orthogonal_four q n hn ho
  exact ⟨by rw [a,b]; ring, by simp [Mask]⟩

/-! ## C. Rooflines and the marginal byte test -/

/-- Issued arithmetic operations per byte of the shared 136-byte record. -/
def intensity (slices rows : ℕ) : ℚ := slices * 1024 * rows / 136

/-- One dot per head, counting two operations per MAC. -/
theorem fp32_intensity (m : ℕ) : intensity 1 m = (128/17)*(m : ℚ) := by unfold intensity; ring

/-- Two dots reread the resident query. The shared packed key and its two scalars remain 136 bytes. -/
theorem two_slice_intensity (m : ℕ) :
    intensity 2 m = (256/17)*(m : ℚ) ∧ 128+4+4 = 136 ∧ m*4*128*4 = 2048*m := by
  exact ⟨by unfold intensity; ring, rfl, by omega⟩

private theorem ridge_cut (s b m : ℕ) (r : ℚ)
    (hl : intensity s b < r) (hh : r < intensity s (b+1)) :
    intensity s m < r ↔ m ≤ b := by
  have mono : Monotone (intensity s) := by
    intro x y h
    unfold intensity
    gcongr
  constructor
  · intro h
    by_contra! hn
    exact (not_lt_of_ge (mono (Nat.succ_le_of_lt hn))) (h.trans hh)
  · intro h
    exact (mono h).trans_lt hl

/-- MI50 peak ridges at 1 TB/s give last bandwidth-side rows one and three. -/
theorem mi50_cutoffs (m : ℕ) :
    (intensity 1 m < 13.4 ↔ m ≤ 1) ∧ (intensity 2 m < 53.6 ↔ m ≤ 3) := by
  constructor <;> apply ridge_cut <;> norm_num [intensity]

/-- FP32 on RTX fits five rows using either the rounded or the bandwidth-normalized ridge. -/
theorem rtx_fp32_cutoff (m : ℕ) :
    (intensity 1 m < 38 ↔ m ≤ 5) ∧ (intensity 1 m < 35.6/0.936 ↔ m ≤ 5) := by
  constructor <;> apply ridge_cut <;> norm_num [intensity]

/-- Normalizing the stipulated RTX TOPS by TB/s shifts both integer cutoffs by one row. -/
theorem rtx_integer_cutoffs (m : ℕ) :
    (intensity 2 m < 71 ↔ m ≤ 4) ∧ (intensity 2 m < 142 ↔ m ≤ 9) ∧
    (intensity 2 m < 71/0.936 ↔ m ≤ 5) ∧ (intensity 2 m < 142/0.936 ↔ m ≤ 10) := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> apply ridge_cut <;> norm_num [intensity]

/-- With a 512-byte marginal refine, the 32-byte saving buys strictly less than 1/16 extra ambiguity. -/
theorem k6_break_even (a₆ a₈ : ℚ) : 104+512*a₆ < 136+512*a₈ ↔ a₆-a₈ < 1/16 := by
  constructor <;> intro h <;> linarith

/-- At common peak and query coefficient, K6's half-step budget exceeds even two matched K8 terms. -/
theorem k6_radius (c : ℝ) (hc : 0 < c) :
    (c/62)/(c/254) = 127/31 ∧ (4 : ℝ) < 127/31 ∧
    (c/62)/(2*(c/254)) = 127/62 ∧ 2*(c/254) < c/62 := by
  refine ⟨?_, by norm_num, ?_, by linarith⟩ <;> field_simp <;> ring

/-! ## D. Obstructions and outward binary32 enclosures -/

/-- At cosine one every subset pays its full independent radius. Either signed endpoint
of the joint L2 envelope then equals the corresponding independent ReLU endpoint. -/
theorem correlated_obstruction (q : Fin 4 → E) (n : ℝ) (hn : ∀ i, ‖q i‖ = n)
    (hc : ∀ i j, i ≠ j → ⟪q i,q j⟫_ℝ = n^2) (a : Fin 4 → ℝ) (e : ℝ) :
    best (fun s => (∑ i ∈ s, a i) + ‖∑ i ∈ s, q i‖*e) =
    ∑ i, max 0 (a i + ‖q i‖*e) := by
  have same (i : Fin 4) : q i = q 0 := by
    by_cases h : i = 0
    · rw [h]
    have hz := norm_sub_sq_real (q i) (q 0)
    rw [hn, hn, hc i 0 h] at hz
    exact sub_eq_zero.mp (norm_eq_zero.mp (by nlinarith [norm_nonneg (q i-q 0)]))
  rw [QFNPerPoolExactScreenAndJointReLU.relu_subset_max]
  congr 1
  funext s
  simp_rw [same, sum_add_distrib, ← sum_mul]
  simp [← Nat.cast_smul_eq_nsmul ℝ, norm_smul]

/-- A small residual coordinate can survive unchanged. With 126 such coordinates the
squared final L2 error exceeds the squared first error divided by 127 squared. -/
theorem measured_contraction_obstruction :
    let t : ℝ := (1/2)/127
    let x := t/4
    |err t (t/2)| = (1/2)/254 ∧ err t x = x ∧ x/254 < |err t x| ∧
      ((1/2 : ℝ)^2 + 126*x^2)/127^2 < 126*(err t x)^2 := by
  dsimp only
  norm_num [err, code, round_eq]

/-- One final rounded multiply-add extends depth one to depth two. The absolute-mass
gamma bound remains valid under cancellation in the normal binary32 regime. -/
theorem combine_guard (x y a b result : ℝ)
    (hx : QSACertifiedQuantizedIndex.Close (1/2^24) 1 x a |x|)
    (hy : QSACertifiedQuantizedIndex.Close (1/2^24) 1 y b |y|)
    (hr : |result-(a+b)| ≤ (1/2^24)*|a+b|) :
    |result-(x+y)| ≤ (2/(2^24-2))*(|x|+|y|) := by
  have h := (QSACertifiedQuantizedIndex.rounded_add (by norm_num : (0:ℝ) ≤ 1/2^24) hx hy hr).2
  apply h.trans
  apply mul_le_mul_of_nonneg_right _ (add_nonneg (abs_nonneg _) (abs_nonneg _))
  norm_num

/-- Round a nonnegative rational significand numerator/denominator to a nearest even integer. -/
def evenIndex (n d : ℕ) : ℕ :=
  let k := n/d
  if 2*(n%d) < d ∨ (2*(n%d) = d ∧ k%2 = 0) then k else k+1

/-- In the binade just below one, the halfway sum rounds to one; its exact value is smaller. -/
theorem cancellation_word :
    let z : ℚ := 1*1 + (1/2^25)*(-1)
    z*2^24 = (2^25-1)/2 ∧ evenIndex (2^25-1) 2 = 2^24 ∧
      1-z = 1/2^25 ∧ z < 1 := by norm_num [evenIndex]

/-- Center rounding and native-reference rounding both widen the comparison interval. -/
theorem outward_screen (ideal proxy center native radius g h : ℝ)
    (hq : |ideal-proxy| ≤ radius) (hc : |proxy-center| ≤ g) (hn : |native-ideal| ≤ h) :
    center-(radius+g+h) ≤ native ∧ native ≤ center+(radius+g+h) := by
  obtain ⟨a,b⟩ := abs_le.mp hq
  obtain ⟨c,d⟩ := abs_le.mp hc
  obtain ⟨e,f⟩ := abs_le.mp hn
  constructor <;> linarith

/-- Even the larger of the stipulated FP and integer ridges is exceeded by prefill. -/
theorem prefill_compute :
    intensity 1 512 = 65536/17 ∧ 35.6/0.936 < intensity 1 512 ∧
    13.4 < intensity 1 512 ∧ intensity 2 512 = 131072/17 ∧
    142/0.936 < intensity 2 512 ∧ 53.6 < intensity 2 512 := by norm_num [intensity]

/-- Single-slice integer fallback doubles row capacity at the same peak operations rate. -/
theorem one_slice_regimes (m : ℕ) :
    (intensity 1 m < 53.6 ↔ m ≤ 7) ∧ (intensity 1 m < 71/0.936 ↔ m ≤ 10) ∧
    (intensity 1 m < 142/0.936 ↔ m ≤ 20) ∧ intensity 1 m*2 = intensity 2 m := by
  refine ⟨?_, ?_, ?_, ?_⟩
  all_goals first | (apply ridge_cut <;> norm_num [intensity]) | (unfold intensity; ring)

end
end MLResearch.QFNDecodeZeroQueryErrorIndexer
