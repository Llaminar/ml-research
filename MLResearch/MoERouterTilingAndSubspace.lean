/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.MTPTileAndThroughput
import MLResearch.ProjectionSubspaceBilinearAndMargin

/-!
# MoE router screening, grouped-GEMM tiling and subspace projections

Router comparisons use real logits. The relative-error analysis fixes the selected IDs
and the stored exponentials. Each addition contributes a factor to every leaf below it.
The tile scheduler emits full largest tiles followed by at most one tail tile.
FLOP ledgers count two operations per multiply-accumulate.
-/

namespace MLResearch.MoERouterTilingAndSubspace

open Finset Matrix

variable {ι κ : Type*}

/-! ## Router order and selected probabilities -/

/-- Any common shift and positive denominator preserve strict logit comparisons. -/
theorem router_order_iff (z : ι → ℝ) (i j : ι) (m : ℝ) {Z : ℝ} (hZ : 0 < Z) :
    Real.exp (z i - m) / Z < Real.exp (z j - m) / Z ↔ z i < z j := by
  rw [div_lt_div_iff_of_pos_right hZ, Real.exp_lt_exp, sub_lt_sub_iff_right]

/-- Equal logits give exactly the same ties before and after normalization. -/
theorem router_tie_iff (z : ι → ℝ) (i j : ι) (m : ℝ) {Z : ℝ} (hZ : 0 < Z) :
    Real.exp (z i - m) / Z = Real.exp (z j - m) / Z ↔ z i = z j := by
  rw [div_left_inj' hZ.ne', Real.exp_eq_exp, sub_left_inj]

/-- Renormalizing on the selected indices cancels the full-row denominator. -/
theorem selected_renormalization (S : Finset ι) (e : ι → ℝ) (i : ι) {Z : ℝ} (hZ : Z ≠ 0) :
    (e i / Z) / (∑ j ∈ S, e j / Z) = e i / (∑ j ∈ S, e j) := by
  rw [← sum_div]
  field_simp

/-- Saved exponentials per row, fraction of the full row, percentage and 48-layer total. -/
theorem qfn_exponential_savings :
    512 - 10 = (502 : ℕ) ∧ (502 : ℚ) / 512 = 251 / 256 ∧
      100 * ((502 : ℚ) / 512) = 98.046875 ∧ 48 * 502 = (24096 : ℕ) := by
  norm_num

/-- A binary sum expanded by leaves. Each path carries its addition-rounding factors.
Short paths can be extended to depth `d` by inserting factors of one. -/
noncomputable def roundedSum {d : ℕ} (S : Finset ι) (v : ι → ℝ) (path : ι → Fin d → ℝ) : ℝ :=
  ∑ j ∈ S, v j * ∏ k, path j k

private theorem scaled_sum_bounds {d : ℕ} (S : Finset ι) (e term : ι → ℝ)
    (path : ι → Fin d → ℝ) {lo hi last : ℝ} (hl : 0 < lo)
    (he : ∀ j ∈ S, 0 ≤ e j) (ht : ∀ j ∈ S, term j ∈ Set.Icc lo hi)
    (hp : ∀ j ∈ S, ∀ k, path j k ∈ Set.Icc lo hi) (hf : last ∈ Set.Icc lo hi) :
    roundedSum S (fun j => e j * term j) path * last ∈
      Set.Icc ((∑ j ∈ S, e j) * lo ^ (d + 2)) ((∑ j ∈ S, e j) * hi ^ (d + 2)) := by
  have bounds (j) (hj : j ∈ S) :
      (∏ k, path j k) ∈ Set.Icc (lo ^ d) (hi ^ d) := by
    constructor
    · simpa using prod_le_prod₀ (s := (univ : Finset (Fin d))) (fun _ _ => hl.le)
        (fun k _ => (hp j hj k).1)
    · simpa using prod_le_prod₀ (s := (univ : Finset (Fin d)))
        (fun k _ => hl.le.trans (hp j hj k).1) (fun k _ => (hp j hj k).2)
  have hlo (j) (hj : j ∈ S) :
      e j * lo ^ (d + 2) ≤ e j * term j * (∏ k, path j k) * last := calc
    _ = e j * lo * lo ^ d * lo := by ring
    _ ≤ _ := by
      have := he j hj
      have := hl.le.trans (ht j hj).1
      have := (pow_pos hl d).le.trans (bounds j hj).1
      have := hl.le.trans hf.1
      gcongr <;> first | exact (ht j hj).1 | exact (bounds j hj).1 | exact hf.1
  have hhi (j) (hj : j ∈ S) :
      e j * term j * (∏ k, path j k) * last ≤ e j * hi ^ (d + 2) := calc
    _ ≤ e j * hi * hi ^ d * hi := by
      have := he j hj
      have := hl.le.trans (ht j hj).1
      have := (pow_pos hl d).le.trans (bounds j hj).1
      have := hl.le.trans hf.1
      have := hl.le.trans (hf.1.trans hf.2)
      gcongr <;> first | exact (ht j hj).2 | exact (bounds j hj).2 | exact hf.2
    _ = _ := by ring
  simpa only [Set.mem_Icc, roundedSum, sum_mul] using And.intro (sum_le_sum hlo) (sum_le_sum hhi)

/-- Ratio of the two computed weights under the multiplicative rounding law. The full path
first divides every stored exponential by the same positive `Z`, with factor `a j`. Both
selected sums have depth at most `d`, and each final division has its own factor. -/
theorem softmax_relative_error_envelope {d : ℕ} (S : Finset ι) {i : ι} (hi : i ∈ S)
    (e a : ι → ℝ) (fullPath directPath : ι → Fin d → ℝ) {u Z f g : ℝ}
    (hu : 0 < u) (hu₁ : u < 1) (hZ : 0 < Z) (he : ∀ j ∈ S, 0 ≤ e j) (hei : 0 < e i)
    (ha : ∀ j ∈ S, a j ∈ Set.Icc (1 - u) (1 + u))
    (hf : f ∈ Set.Icc (1 - u) (1 + u)) (hg : g ∈ Set.Icc (1 - u) (1 + u))
    (hfull : ∀ j ∈ S, ∀ k, fullPath j k ∈ Set.Icc (1 - u) (1 + u))
    (hdirect : ∀ j ∈ S, ∀ k, directPath j k ∈ Set.Icc (1 - u) (1 + u)) :
    let p := fun j => e j / Z * a j
    let full := p i / roundedSum S p fullPath * f
    let direct := e i / roundedSum S e directPath * g
    full / direct ∈ Set.Icc (((1 - u) / (1 + u)) ^ (d + 2))
      (((1 + u) / (1 - u)) ^ (d + 2)) := by
  dsimp only
  let E := ∑ j ∈ S, e j
  have hE : 0 < E := sum_pos' he ⟨i, hi, hei⟩
  have hl : 0 < 1 - u := sub_pos.mpr hu₁
  have hh : 0 < 1 + u := by linarith
  let A := roundedSum S e directPath * a i * f
  let B := roundedSum S (fun j => e j * a j) fullPath * g
  have hA : A ∈ Set.Icc (E * (1 - u) ^ (d + 2)) (E * (1 + u) ^ (d + 2)) := by
    have h := scaled_sum_bounds S e (fun _ => a i) directPath hl he (fun _ _ => ha i hi) hdirect hf
    simpa only [A, E, roundedSum, sum_mul, mul_right_comm (e _) (a i)] using h
  have hB : B ∈ Set.Icc (E * (1 - u) ^ (d + 2)) (E * (1 + u) ^ (d + 2)) :=
    scaled_sum_bounds S e a fullPath hl he ha hfull hg
  have hBpos : 0 < B := (mul_pos hE (pow_pos hl _)).trans_le hB.1
  have hsum : roundedSum S (fun j => e j / Z * a j) fullPath =
      roundedSum S (fun j => e j * a j) fullPath / Z := by
    simp only [roundedSum, sum_div]
    exact sum_congr rfl fun j _ => by ring
  have hratio : (e i / Z * a i / roundedSum S (fun j => e j / Z * a j) fullPath * f) /
      (e i / roundedSum S e directPath * g) = A / B := by
    rw [hsum]
    dsimp only [A, B]
    simp only [div_eq_mul_inv, _root_.mul_inv_rev, inv_inv]
    field_simp
  rw [hratio, div_pow, div_pow]
  constructor
  · apply (div_le_div_iff₀ (pow_pos hh _) hBpos).2
    calc
      _ ≤ (1 - u) ^ (d + 2) * (E * (1 + u) ^ (d + 2)) := by gcongr; exact hB.2
      _ = (E * (1 - u) ^ (d + 2)) * (1 + u) ^ (d + 2) := by ring
      _ ≤ _ := by gcongr; exact hA.1
  · apply (div_le_div_iff₀ hBpos (pow_pos hl _)).2
    calc
      _ ≤ (E * (1 + u) ^ (d + 2)) * (1 - u) ^ (d + 2) := by gcongr; exact hA.2
      _ = (1 + u) ^ (d + 2) * (E * (1 - u) ^ (d + 2)) := by ring
      _ ≤ _ := by gcongr; exact hB.1

/-- Binary32 depth-nine relative excess in units of both roundoff and machine epsilon. -/
theorem binary32_depth_nine_certificate :
    let u := (2 : ℝ) ^ (-24 : ℤ)
    let δ := ((1 + u) / (1 - u)) ^ 11 - 1
    δ < 23 * u ∧ δ < 23 * (2 : ℝ) ^ (-23 : ℤ) := by
  norm_num

/-- Binary32 depth-four relative excess in units of both roundoff and machine epsilon. -/
theorem binary32_depth_four_certificate :
    let u := (2 : ℝ) ^ (-24 : ℤ)
    let δ := ((1 + u) / (1 - u)) ^ 6 - 1
    δ < 13 * u ∧ δ < 13 * (2 : ℝ) ^ (-23 : ℤ) := by
  norm_num

/-- A nonnegative finite binary32 word decoded in integer multiples of the least
subnormal. Its high field is the biased exponent and its low 23 bits are the fraction. -/
def binary32Units (word : ℕ) : ℕ :=
  if word < 2 ^ 23 then word
  else (2 ^ 23 + word % 2 ^ 23) * 2 ^ (word / 2 ^ 23 - 1)

private theorem binary32_next (n : ℕ) :
    binary32Units (n + 1) = binary32Units n + 2 ^ (n / 2 ^ 23 - 1) := by
  norm_num [binary32Units]
  by_cases hs : n < 8388608
  · have he : n / 8388608 = 0 := by omega
    by_cases ht : n + 1 < 8388608
    · simp [hs, ht, he]
    · have hn : n = 8388607 := by omega
      subst n
      decide
  · have ht : ¬n + 1 < 8388608 := by omega
    simp only [ite_eq_right hs, ite_eq_right ht]
    by_cases hc : n % 8388608 + 1 < 8388608
    · have he : (n + 1) / 8388608 = n / 8388608 := by omega
      have hm : (n + 1) % 8388608 = n % 8388608 + 1 := by omega
      rw [he, hm]
      ring
    · have he : (n + 1) / 8388608 = n / 8388608 + 1 := by omega
      have hm : (n + 1) % 8388608 = 0 := by omega
      have hl : n % 8388608 = 8388607 := by omega
      have hexp : n / 8388608 = n / 8388608 - 1 + 1 := by omega
      rw [he, hm, hl, Nat.add_sub_cancel, add_zero]
      conv_lhs => rw [hexp, pow_succ]
      ring

private theorem ulp_distance_of_ratio {u R : ℝ} (v : ℕ → ℝ) {steps cap : ℕ}
    (hv : 0 < v 0) (hu : 0 < u) (hgap : ∀ j < steps, u * v 0 ≤ v (j + 1) - v j)
    (hratio : v steps / v 0 ≤ R) (hcap : R - 1 < (cap : ℝ) * u) : steps ≤ cap := by
  have h : ∀ j ≤ steps, (j : ℝ) * (u * v 0) ≤ v j - v 0 := by
    intro j
    induction j with
    | zero => simp
    | succ j ih =>
      intro hj
      rw [Nat.cast_succ, add_mul, one_mul]
      linarith [ih (by omega), hgap j (by omega)]
  have hlt := mul_lt_mul_of_pos_right hcap hv
  have hsteps : (steps : ℝ) * (u * v 0) < cap * (u * v 0) := by
    nlinarith only [h steps le_rfl, (div_le_iff₀ hv).1 hratio, hlt]
  exact_mod_cast (lt_of_mul_lt_mul_right hsteps (mul_nonneg hu.le hv.le)).le

/-- For ordered positive binary32 outputs, the ratio certificates imply at most 23
or 13 adjacent word steps. The integer decoder covers every finite nonnegative binade. -/
theorem binary32_ulp_distance (lo hi : Fin (255 * 2 ^ 23)) (hle : lo ≤ hi)
    (hpos : 0 < binary32Units lo) :
    let u := (2 : ℝ) ^ (-24 : ℤ)
    let ratio := (binary32Units hi : ℝ) / binary32Units lo
    (ratio ≤ ((1 + u) / (1 - u)) ^ 11 → hi.val - lo.val ≤ 23) ∧
      (ratio ≤ ((1 + u) / (1 - u)) ^ 6 → hi.val - lo.val ≤ 13) := by
  intro u ratio
  let v (j : ℕ) : ℝ := binary32Units (lo.val + j)
  have h0 : v 0 = binary32Units lo := by simp [v]
  have hlast : v (hi.val - lo.val) = binary32Units hi := by
    simp [v, Nat.add_sub_of_le (show lo.val ≤ hi.val from hle)]
  have hscale : binary32Units lo ≤ 16777216 * 2 ^ (lo.val / 8388608 - 1) := by
    unfold binary32Units
    norm_num
    split
    · rename_i h
      have he : lo.val / 8388608 = 0 := by omega
      simp [he]
      omega
    · apply Nat.mul_le_mul_right
      omega
  have gap (j : ℕ) : u * v 0 ≤ v (j + 1) - v j := by
    have he : lo.val / 8388608 - 1 ≤ (lo.val + j) / 8388608 - 1 := by omega
    have h := hscale.trans (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide) he))
    dsimp only [v]
    rw [← Nat.add_assoc, binary32_next, Nat.cast_add, add_sub_cancel_left, Nat.add_zero]
    norm_num [u]
    have hreal : (binary32Units lo : ℝ) ≤ 16777216 * (2 : ℝ) ^ ((lo.val + j) / 8388608 - 1) :=
      by exact_mod_cast h
    linarith only [hreal]
  have count (R : ℝ) (cap : ℕ) (hR : ratio ≤ R) (hc : R - 1 < cap * u) :
      hi.val - lo.val ≤ cap := by
    apply ulp_distance_of_ratio v (by rw [h0]; exact_mod_cast hpos) (by norm_num [u])
      (fun j _ => gap j) _ hc
    simpa only [h0, hlast] using hR
  exact ⟨fun h => count _ 23 h binary32_depth_nine_certificate.1,
    fun h => count _ 13 h binary32_depth_four_certificate.1⟩

/-! ## Certified row screening -/

/-- Euclidean norm of a coordinate vector. -/
noncomputable def euclideanNorm [Fintype ι] (v : ι → ℝ) : ℝ := √(v ⬝ᵥ v)

/-- An orthonormal-column transform preserves dot products. Cauchy–Schwarz prices the
encoded row residual in the Euclidean norm, including for block Hadamard transforms. -/
theorem orthogonal_row_screen [Fintype ι] [DecidableEq ι] [Fintype κ]
    (T : Matrix κ ι ℝ) (hT : Tᵀ * T = 1) (w x : ι → ℝ) (q : κ → ℝ) :
    |w ⬝ᵥ x - q ⬝ᵥ (T *ᵥ x)| ≤
      euclideanNorm (T *ᵥ w - q) * euclideanNorm x := by
  have iso (v y : ι → ℝ) : (T *ᵥ v) ⬝ᵥ (T *ᵥ y) = v ⬝ᵥ y := by
    rw [dotProduct_mulVec, ← mulVec_transpose, mulVec_mulVec, hT, one_mulVec]
  let v := T *ᵥ w - q
  let y := T *ᵥ x
  have cs : |v ⬝ᵥ y| ≤ euclideanNorm v * euclideanNorm y := calc
    _ ≤ ∑ i, |v i * y i| := abs_sum_le_sum_abs ..
    _ ≤ _ := by
      simpa only [abs_mul, sq_abs, euclideanNorm, dotProduct, ← sq] using
        Real.sum_mul_le_sqrt_mul_sqrt univ (fun i => |v i|) (fun i => |y i|)
  simpa only [v, y, euclideanNorm, sub_dotProduct, iso] using cs

/-- A strictly screened row loses to every certified seed, even when seeds tie. -/
theorem strict_topk_exclusion (S : Finset ι) (score lower upper : ι → ℝ) (j : ι) (t : ℝ)
    (hj : score j ≤ upper j) (hex : upper j < t)
    (hs : ∀ i ∈ S, t ≤ lower i) (hl : ∀ i ∈ S, lower i ≤ score i) :
    ∀ i ∈ S, score j < score i :=
  fun i hi => (hj.trans_lt hex).trans_le ((hs i hi).trans (hl i hi))

/-- Full-width INT4 and INT8 dots plus exact rows. For even width `2 * h`, the
FP32 rows saved must pay for both packed tiers and their twelve-byte row headers. -/
theorem two_tier_break_even (N h M J : ℕ) :
    2 * (2 * h) * N ≤ 2 * (2 * h) * (N + M + J) ∧
      (N * (h + 12) + M * (2 * h + 12) + 4 * (2 * h) * J < 4 * (2 * h) * N ↔
        N * (h + 12) + M * (2 * h + 12) < 4 * (2 * h) * (N - J)) := by
  exact ⟨Nat.mul_le_mul_left _ (by omega), by rw [Nat.mul_sub]; omega⟩

/-- Both rank projections and all exact candidates are charged against the dense dot cost. -/
theorem svd_screen_break_even (N D r J : ℝ) :
    2 * (r * (D + N) + J * D) < 2 * N * D ↔ r * (D + N) < (N - J) * D := by
  constructor <;> intro h <;> linarith

/-- Peaked QFN head with five INT8 refinements, ten FP32 rows and 34-byte Q8_0 blocks. -/
theorem qfn_lm_head_payload :
    248320 * (1280 + 12) + 5 * (2560 + 12) + 4 * 2560 * 10 = (320944700 : ℕ) ∧
      4 * 248320 * 2560 = (2542796800 : ℕ) ∧
      248320 * (2560 / 32) * 34 = (675430400 : ℕ) ∧
      (320944700 : ℕ) < 675430400 ∧ (675430400 : ℕ) < 2542796800 ∧
      2 * 2560 * (248320 + 5 + 10) = (1271475200 : ℕ) ∧
      2 * 2560 * 248320 = (1271398400 : ℕ) := by decide

/-! ## Fixed-width grouped GEMM -/

open MLResearch.MTPTileAndThroughput (passes passes_le_iff)

/-- Rounding any population up to a full tile adds at most one tile minus one row. -/
theorem single_tile_padding (n : ℕ) {T : ℕ} (hT : 0 < T) :
    n ≤ T * passes n T ∧ T * passes n T ≤ n + (T - 1) := by
  rw [Nat.mul_comm T]
  refine ⟨(passes_le_iff n T _ hT).1 le_rfl, ?_⟩
  simpa only [passes, Nat.add_sub_assoc (by omega : 1 ≤ T)] using
    Nat.div_mul_le_self (n + T - 1) T

/-- The dispatch count is `k * B`. Summing the tile slack costs at most `T - 1`
rows for each expert in the active set. -/
theorem active_expert_padding (active : Finset ι) (n : ι → ℕ) {T k B : ℕ}
    (hT : 0 < T) (hdispatch : ∑ e ∈ active, n e = k * B) :
    k * B ≤ ∑ e ∈ active, T * passes (n e) T ∧
      (∑ e ∈ active, T * passes (n e) T) ≤ k * B + active.card * (T - 1) := by
  rw [← hdispatch]
  constructor
  · exact sum_le_sum fun e _ => (single_tile_padding (n e) hT).1
  · simpa [sum_add_distrib] using
      (sum_le_sum (s := active) fun e _ => (single_tile_padding (n e) hT).2)

/-- Balanced dispatch to all 512 experts, including row counts, dead fraction and
gate/up/down FLOPs at hidden width 2560 and expert width 640. -/
theorem qfn_tile_waste :
    512 * (64 * passes 10 64) = 32768 ∧ 512 * 10 = (5120 : ℕ) ∧
      (32768 : ℚ) / 5120 = 32 / 5 ∧ (32 : ℚ) / 5 = 6.4 ∧
      32768 - 5120 = (27648 : ℕ) ∧ (27648 : ℚ) / 32768 = 27 / 32 ∧
      100 * ((27 : ℚ) / 32) = 84.375 ∧
      32768 * (6 * 2560 * 640) = (322122547200 : ℕ) ∧
      5120 * (6 * 2560 * 640) = (50331648000 : ℕ) := by
  norm_num [passes]

/-! ## Sharp worst-case ratio for one tail tile

A finite set of positive widths represents the strictly increasing sequence in sorted order.
Its predecessor function supplies the initial sentinel zero.
-/

/-- Largest width strictly below `b`, with zero for the first bucket. -/
def previousBucket (widths : Finset ℕ) (b : ℕ) : ℕ := (widths.filter (· < b)).sup id

/-- Smallest width covering `r`, or zero if no width covers it. -/
def firstFit (widths : Finset ℕ) (r : ℕ) : ℕ :=
  let fits := widths.filter (r ≤ ·)
  if h : fits.Nonempty then fits.min' h else 0

/-- Issue all full largest tiles, then round a nonzero remainder to its first fitting width. -/
def bucketIssued (widths : Finset ℕ) (hw : widths.Nonempty) (n : ℕ) : ℕ :=
  let t := widths.max' hw
  let r := n % t
  n / t * t + if r = 0 then 0 else firstFit widths r

/-- Ratio at the first occupancy served by bucket `b`. -/
def bucketEntryRatio (widths : Finset ℕ) (b : ℕ) : ℚ :=
  (b : ℚ) / (previousBucket widths b + 1 : ℕ)

/-- Maximum of the entry ratios over the actual widths. -/
def worstBucketRatio (widths : Finset ℕ) (hw : widths.Nonempty) : ℚ :=
  widths.sup' hw (bucketEntryRatio widths)

private theorem first_fit_spec {W : Finset ℕ} {r t : ℕ} (ht : t ∈ W) (hrt : r ≤ t) :
    firstFit W r ∈ W ∧ r ≤ firstFit W r ∧
      ∀ b ∈ W, r ≤ b → firstFit W r ≤ b := by
  have h : (W.filter (r ≤ ·)).Nonempty := ⟨t, mem_filter.mpr ⟨ht, hrt⟩⟩
  simp only [firstFit, dite_eq_left h]
  have hm := mem_filter.mp (min'_mem _ h)
  exact ⟨hm.1, hm.2, fun b hb hr => min'_le _ b (mem_filter.mpr ⟨hb, hr⟩)⟩

private theorem previous_bucket_lt {W : Finset ℕ} {b : ℕ} (hb : 0 < b) :
    previousBucket W b < b :=
  (Finset.sup_lt_iff hb).2 fun _ hc => (mem_filter.mp hc).2

/-- Every positive occupancy, including arbitrarily many full tiles, obeys the largest
entry ratio. -/
theorem bucket_ratio_upper (W : Finset ℕ) (hw : W.Nonempty) (hpos : ∀ b ∈ W, 0 < b)
    (n : ℕ) (hn : 0 < n) : (bucketIssued W hw n : ℚ) / n ≤ worstBucketRatio W hw := by
  let t := W.max' hw
  let r := n % t
  let c := n / t * t
  let R := worstBucketRatio W hw
  have ht : t ∈ W := max'_mem W hw
  have hr : r < t := Nat.mod_lt n (hpos t ht)
  have hsplit : c + r = n := Nat.div_add_mod' n t
  have entry (b) (hb : b ∈ W) : (b : ℚ) ≤ R * (previousBucket W b + 1 : ℕ) :=
    (div_le_iff₀ (by positivity)).1 (le_sup' (f := bucketEntryRatio W) hb)
  have hone : 1 ≤ R := calc
    1 ≤ bucketEntryRatio W t := (one_le_div (by positivity)).2 (by
      exact_mod_cast (previous_bucket_lt (W := W) (hpos t ht)))
    _ ≤ R := le_sup' (f := bucketEntryRatio W) ht
  have htail : ((if r = 0 then 0 else firstFit W r : ℕ) : ℚ) ≤ R * r := by
    by_cases hz : r = 0
    · simp [hz]
    · obtain ⟨hb, _, hmin⟩ := first_fit_spec ht hr.le
      have hp : previousBucket W (firstFit W r) < r := by
        apply (Finset.sup_lt_iff (Nat.pos_of_ne_zero hz)).2
        intro b h
        obtain ⟨hmem, hlt⟩ := mem_filter.mp h
        exact lt_of_not_ge fun hge => hlt.not_ge (hmin b hmem hge)
      rw [ite_eq_right hz]
      exact (entry _ hb).trans (mul_le_mul_of_nonneg_left
        (by exact_mod_cast hp : ((previousBucket W (firstFit W r) + 1 : ℕ) : ℚ) ≤ r)
        (zero_le_one.trans hone))
  apply (div_le_iff₀ (by exact_mod_cast hn)).2
  change ((c + (if r = 0 then 0 else firstFit W r) : ℕ) : ℚ) ≤ R * n
  rw [← hsplit, Nat.cast_add, Nat.cast_add, mul_add]
  exact add_le_add (le_mul_of_one_le_left (by positivity) hone) htail

/-- Every individual entry ratio is attained, including when an entry fills a largest tile. -/
theorem bucket_entry_attained (W : Finset ℕ) (hw : W.Nonempty) {b : ℕ}
    (hb : b ∈ W) (hbpos : 0 < b) :
    let n := previousBucket W b + 1
    bucketIssued W hw n = b ∧ (bucketIssued W hw n : ℚ) / n = bucketEntryRatio W b := by
  intro n
  have hn : 0 < n := Nat.succ_pos _
  have hnb : n ≤ b := previous_bucket_lt hbpos
  have hbt := le_max' W b hb
  have hfit : firstFit W n = b := by
    obtain ⟨hm, hcov, hmin⟩ := first_fit_spec hb hnb
    apply le_antisymm (hmin b hb hnb)
    by_contra! hlt
    have hle : firstFit W n ≤ previousBucket W b :=
      le_sup (f := id) (mem_filter.mpr ⟨hm, hlt⟩)
    exact (Nat.not_succ_le_self _) (hcov.trans hle)
  have hi : bucketIssued W hw n = b := by
    rcases lt_or_eq_of_le (hnb.trans hbt) with hlt | heq
    · simp [bucketIssued, Nat.div_eq_of_lt hlt, Nat.mod_eq_of_lt hlt, hn.ne', hfit]
    · have hpos : 0 < W.max' hw := heq ▸ hn
      have hbmax : b = W.max' hw := le_antisymm hbt (heq ▸ hnb)
      simp [bucketIssued, heq, Nat.div_self hpos, hbmax]
  exact ⟨hi, by rw [hi]; rfl⟩

/-- The finite maximum is the greatest actual issue ratio over all positive populations. -/
theorem bucket_ratio_is_greatest (W : Finset ℕ) (hw : W.Nonempty) (hp : ∀ b ∈ W, 0 < b) :
    IsGreatest {q : ℚ | ∃ n : ℕ, 0 < n ∧ (bucketIssued W hw n : ℚ) / n = q}
      (worstBucketRatio W hw) := by
  obtain ⟨b, hb, he⟩ := W.exists_mem_eq_sup' hw (bucketEntryRatio W)
  constructor
  · exact ⟨_, Nat.succ_pos _, (bucket_entry_attained W hw hb (hp b hb)).2.trans he.symm⟩
  · rintro _ ⟨n, hn, rfl⟩
    exact bucket_ratio_upper W hw hp n hn

/-- Through width 64 the dyadic policy attains its maximum at 33 rows. -/
theorem dyadic_bucket_ratio :
    let W : Finset ℕ := {1, 2, 4, 8, 16, 32, 64}
    let hw : W.Nonempty := by decide
    worstBucketRatio W hw = 64 / 33 ∧ bucketIssued W hw 33 = 64 ∧ (64 : ℚ) / 33 < 2 := by
  dsimp only
  refine ⟨?_, ?_, by norm_num⟩
  · norm_num [worstBucketRatio, bucketEntryRatio, previousBucket, filter_insert, filter_singleton,
      sup'_insert, sup_insert]
  · decide

/-- With first width 16, a single row incurs the sharp factor sixteen. -/
theorem coarse_bucket_singleton :
    let W : Finset ℕ := {16, 32, 64}
    let hw : W.Nonempty := by decide
    bucketIssued W hw 1 = 16 ∧ worstBucketRatio W hw = 16 := by
  dsimp only
  refine ⟨by decide, ?_⟩
  norm_num [worstBucketRatio, bucketEntryRatio, previousBucket, filter_insert, filter_singleton,
    sup'_insert, sup_insert]

/-! ## SwiGLU perturbations and P4 FLOP ledgers -/

/-- Exact change in a gated product for a simultaneous gate and up perturbation. -/
theorem swiglu_perturbation_identity (f : ℝ → ℝ) (g u a b : ℝ) :
    f (g + a) * (u + b) - f g * u = (f (g + a) - f g) * (u + b) + f g * b := by ring

/-- A nonnegative local Lipschitz bound for the gate propagates to a componentwise radius. -/
theorem swiglu_componentwise_bound (f : ℝ → ℝ) {g u a b L A B : ℝ}
    (hL : 0 ≤ L) (ha : |a| ≤ A) (hb : |b| ≤ B) (hf : |f (g + a) - f g| ≤ L * |a|) :
    |f (g + a) * (u + b) - f g * u| ≤ L * A * (|u| + B) + |f g| * B := by
  rw [swiglu_perturbation_identity]
  refine (abs_add_le ..).trans ?_
  rw [abs_mul, abs_mul]
  have hg := hf.trans (mul_le_mul_of_nonneg_left ha hL)
  exact add_le_add (mul_le_mul hg ((abs_add_le u b).trans (add_le_add_right hb _))
    (abs_nonneg _) ((abs_nonneg _).trans hg)) (mul_le_mul_of_nonneg_left hb (abs_nonneg _))

/-- P4 GEMM/GEMV/dot work for an accepted batch with rank `r` and `s` promoted rows.
The first term sums the two Gram–Schmidt projection dots and the norm dot over basis rows.
The second term forms the coefficients and checks the reconstructed batch. -/
def p4GemmFlops (B D m r s : ℕ) : ℕ :=
  2 * D * r ^ 2 + 4 * B * D * r + 2 * ((r + s) * D * m + (B - s) * r * m)

/-- Batch 512, rank eight and two promoted rows for the shared gate/up and the router. -/
theorem p4_shared_router_flops :
    2 * 512 * 2560 * 1280 = (3355443200 : ℕ) ∧ p4GemmFlops 512 2560 1280 8 2 = 118251520 ∧
      28 * p4GemmFlops 512 2560 1280 8 2 < 2 * 512 * 2560 * 1280 ∧
      2 * 512 * 2560 * 512 = (1342177280 : ℕ) ∧ p4GemmFlops 512 2560 512 8 2 = 72663040 ∧
      18 * p4GemmFlops 512 2560 512 8 2 < 2 * 512 * 2560 * 512 := by decide

/-- Batch 512, planted rank eight and zero promotions for HC down and one HC up bank. -/
theorem p4_hc_projection_flops :
    2 * 512 * 10240 * 320 = (3355443200 : ℕ) ∧ p4GemmFlops 512 10240 320 8 0 = 224133120 ∧
      149 * p4GemmFlops 512 10240 320 8 0 < 10 * (2 * 512 * 10240 * 320) ∧
      2 * 512 * 320 * 10240 = (3355443200 : ℕ) ∧ p4GemmFlops 512 320 10240 8 0 = 141598720 ∧
      236 * p4GemmFlops 512 320 10240 8 0 < 10 * (2 * 512 * 320 * 10240) := by decide

/-- Gate/up ledger for 411 and 415 dispatched rows at a hot expert, given an accepted
rank-eight batch with zero promotions. -/
theorem p4_hot_expert_flops :
    2 * 411 * 2560 * 1280 = (2693529600 : ℕ) ∧ p4GemmFlops 411 2560 1280 8 0 = 94842880 ∧
      28 * p4GemmFlops 411 2560 1280 8 0 < 2 * 411 * 2560 * 1280 ∧
      2 * 415 * 2560 * 1280 = (2719744000 : ℕ) ∧ p4GemmFlops 415 2560 1280 8 0 = 95252480 ∧
      28 * p4GemmFlops 415 2560 1280 8 0 < 2 * 415 * 2560 * 1280 := by decide

end MLResearch.MoERouterTilingAndSubspace
