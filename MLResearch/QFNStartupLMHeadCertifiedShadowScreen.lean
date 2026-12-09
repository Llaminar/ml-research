/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.Common
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-! # Certified screening of a vocabulary-sharded output projection -/

namespace MLResearch.QFNStartupLMHeadCertifiedShadowScreen

open Finset
open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

section Decisions

/-- A precomputed upper norm bounds the real dot error for every future activation. -/
theorem shadow_enclosure (w q h : E) (r : ℝ) (hr : ‖w-q‖ ≤ r) :
    |⟪w,h⟫_ℝ - ⟪q,h⟫_ℝ| ≤ r * ‖h‖ := by
  rw [← inner_sub_left]
  exact (abs_real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right hr (norm_nonneg _))

/-- Telescoping through the shadow row and the original activation needs two error terms. -/
theorem quantized_input_enclosure (w q h a : E) (r : ℝ) (hr : ‖w-q‖ ≤ r) :
    |⟪w,h⟫_ℝ - ⟪q,a⟫_ℝ| ≤ r * ‖h‖ + ‖q‖ * ‖h-a‖ := by
  calc
    _ = |(⟪w,h⟫_ℝ - ⟪q,h⟫_ℝ) + ⟪q,h-a⟫_ℝ| := by rw [inner_sub_right]; ring_nf
    _ ≤ _ := (abs_add_le ..).trans
      (add_le_add (shadow_enclosure w q h r hr) (abs_real_inner_le_norm q (h-a)))

/-- Include both arithmetic implementations' rounding budgets before comparing a native word. -/
theorem native_enclosure (z dot shadow center n r c : ℝ)
    (hn : |z-dot| ≤ n) (hr : |dot-shadow| ≤ r) (hc : |shadow-center| ≤ c) :
    center-(n+r+c) ≤ z ∧ z ≤ center+(n+r+c) := by
  rw [abs_le] at hn hr hc
  constructor <;> linarith

/-- A tied upper endpoint can be discarded precisely on the losing side of the ID tie rule. -/
theorem greedy_defOut (z u bestScore : ℝ) (i best : ℕ) (hu : z ≤ u)
    (hout : u < bestScore ∨ u = bestScore ∧ best < i) :
    ¬ (bestScore < z ∨ z = bestScore ∧ i < best) := by
  rcases hout with h | ⟨h, hid⟩ <;> grind

/-- Any k distinct certified lower witnesses bound the entire native ordered prefix from below. -/
theorem kth_lower_witnesses (front back : List ℕ) (cert : Finset ℕ) (lo z : ℕ → ℝ)
    (t : ℝ) (hk : front.length ≤ cert.card)
    (hc : ∀ i ∈ cert, i ∈ front ++ back ∧ t ≤ lo i ∧ lo i ≤ z i)
    (hs : ∀ i ∈ front, ∀ j ∈ back, z j ≤ z i) : ∀ i ∈ front, t ≤ z i := by
  intro i hi
  by_cases h : cert ⊆ front.toFinset
  · have he := eq_of_subset_of_card_le h (front.toFinset_card_le.trans hk)
    have hj := hc i (he ▸ List.mem_toFinset.mpr hi)
    exact hj.2.1.trans hj.2.2
  · obtain ⟨j, hj, hj'⟩ := Finset.not_subset.mp h
    obtain ⟨hm, hl, hz⟩ := hc j hj
    have hb := (List.mem_append.mp hm).resolve_left (fun m => hj' (List.mem_toFinset.mpr m))
    exact hl.trans (hz.trans (hs i hi j hb))

/-- Filtering a native-order traversal at the certified cut preserves its k IDs and score words. -/
theorem ordered_topK_words (front back : List ℕ) (z upper : ℕ → ℝ) (t : ℝ)
    (keep : ℕ → Bool) (word replay : ℕ → UInt32)
    (ht : ∀ i ∈ front, t ≤ z i) (hu : ∀ i, z i ≤ upper i)
    (hk : ∀ i, t ≤ upper i → keep i) (hw : ∀ i, keep i → replay i = word i) :
    let result := ((front ++ back).filter keep).take front.length
    result = front ∧ result.map (fun i => (i, replay i)) = front.map (fun i => (i, word i)) := by
  have hf : ∀ i ∈ front, keep i := fun i hi => hk i ((ht i hi).trans (hu i))
  simp only [List.filter_append, List.filter_eq_self.mpr hf, List.take_left, true_and]
  exact List.map_congr_left fun i hi => by rw [hw i (hf i hi)]

/-- Non-strict dominance on finite native scores, with global IDs breaking ties. -/
def dominates {ι : Type*} [LinearOrder ι] (z : ι → ℝ) (a b : ι) : Prop := z b < z a ∨ z b = z a ∧ a ≤ b

/-- A winner of the shard winners dominates every original row, including locally pruned rows. -/
theorem shard_global_argmax {P ι : Type*} [LinearOrder ι] (z : ι → ℝ) (owner : ι → P)
    (winner : P → ι) (keep : ι → Prop) (g : P)
    (hl : ∀ i, keep i → dominates z (winner (owner i)) i)
    (hd : ∀ i, ¬ keep i → ∃ j, owner j = owner i ∧ keep j ∧ dominates z j i)
    (hg : ∀ p, dominates z (winner g) (winner p)) : ∀ i, dominates z (winner g) i := by
  have trans {a b c : ι} (x : dominates z a b) (y : dominates z b c) : dominates z a c := by
    unfold dominates at *
    grind
  intro i
  apply trans (hg (owner i))
  by_cases h : keep i
  · exact hl i h
  · obtain ⟨j, he, hj, hji⟩ := hd i h
    exact trans (he ▸ hl j hj) hji

end Decisions

section Channels

/-- Coordinate restriction in the original Euclidean space, with zero fill. -/
noncomputable def mask {d : ℕ} (S : Finset (Fin d)) (x : EuclideanSpace ℝ (Fin d)) :
    EuclideanSpace ℝ (Fin d) := WithLp.toLp 2 (fun j => if j ∈ S then x j else 0)

/-- Coordinate splitting reconstructs the input, and any cold vector is orthogonal to hot input. -/
theorem channel_decomposition {d : ℕ} (S : Finset (Fin d)) (x y : EuclideanSpace ℝ (Fin d)) :
    mask S x + mask Sᶜ x = x ∧ ⟪mask Sᶜ y, mask S x⟫_ℝ = 0 ∧
      x - (mask S x + mask Sᶜ y) = mask Sᶜ (x-y) := by
  refine ⟨?_, ?_, ?_⟩
  · ext j
    by_cases hj : j ∈ S <;> simp [mask, hj]
  · rw [PiLp.inner_apply]
    apply sum_eq_zero
    intro j _
    by_cases hj : j ∈ S <;> simp [mask, hj]
  · ext j
    by_cases hj : j ∈ S <;> simp [mask, hj]

/-- Pythagoras converts the measured hot energy fraction into the exact cold norm. -/
theorem cold_norm (s t : E) (η : ℝ) (ho : ⟪s,t⟫_ℝ = 0)
    (hη : η ≤ 1) (he : ‖s‖^2 = η * ‖s+t‖^2) :
    ‖t‖ = Real.sqrt (1-η) * ‖s+t‖ := by
  have hp := norm_add_sq_real s t
  rw [ho] at hp
  have hh := Real.sq_sqrt (sub_nonneg.mpr hη)
  have eq : ‖t‖^2 = (Real.sqrt (1-η) * ‖s+t‖)^2 := by rw [mul_pow, hh]; linarith
  nlinarith only [eq, norm_nonneg t, mul_nonneg (Real.sqrt_nonneg (1-η)) (norm_nonneg (s+t))]

/-- With the hot coordinates exact the residual sees only the cold activation. -/
theorem split_enclosure (e s t : E) (η : ℝ) (ho : ⟪s,t⟫_ℝ = 0) (hη : η ≤ 1)
    (he : ‖s‖^2 = η * ‖s+t‖^2) (hz : ⟪e,s⟫_ℝ = 0) :
    |⟪e,s+t⟫_ℝ| ≤ ‖e‖ * Real.sqrt (1-η) * ‖s+t‖ := by
  rw [inner_add_right, hz, zero_add, mul_assoc, ← cold_norm s t η ho hη he]
  exact abs_real_inner_le_norm _ _

/-- Positive activation, unsplit radius and hot fraction give strict tightening. -/
theorem split_strict (r cold H η : ℝ) (hr : 0 < r) (hc : cold ≤ r) (hh : 0 < H)
    (hη : 0 < η) (hu : η ≤ 1) : cold * Real.sqrt (1-η) * H < r*H := by
  have h := Real.sq_sqrt (sub_nonneg.mpr hu)
  have hf : Real.sqrt (1-η) < 1 := by nlinarith [Real.sqrt_nonneg (1-η)]
  exact mul_lt_mul_of_pos_right ((mul_le_mul_of_nonneg_right hc (Real.sqrt_nonneg _)).trans_lt
    (by simpa using mul_lt_mul_of_pos_left hf hr)) hh

/-- The block energy profile stores one Euclidean length per block. -/
noncomputable def profile {G : ℕ} (e : Fin G → E) : EuclideanSpace ℝ (Fin G) :=
  WithLp.toLp 2 (fun g => ‖e g‖)

/-- Summing blockwise error radii lies between absolute dot error and the global radius. -/
theorem block_enclosure {G : ℕ} (e h : Fin G → E) :
    |∑ g, ⟪e g,h g⟫_ℝ| ≤ ∑ g, ‖e g‖ * ‖h g‖ ∧
      (∑ g, ‖e g‖ * ‖h g‖) ≤ ‖profile e‖ * ‖profile h‖ := by
  constructor
  · exact (abs_sum_le_sum_abs ..).trans (sum_le_sum fun g _ => abs_real_inner_le_norm _ _)
  · simpa [PiLp.inner_apply, profile, mul_comm] using real_inner_le_norm (profile e) (profile h)

omit [InnerProductSpace ℝ E] in
/-- Normalized proportionality characterizes equality and its failure characterizes strict gain,
including zero energy profiles without division. -/
theorem block_equality {G : ℕ} (e h : Fin G → E) :
    let a := profile e
    let b := profile h
    ((∑ g, ‖e g‖ * ‖h g‖) = ‖a‖*‖b‖ ↔ ‖b‖ • a = ‖a‖ • b) ∧
    ((∑ g, ‖e g‖ * ‖h g‖) < ‖a‖*‖b‖ ↔ ‖b‖ • a ≠ ‖a‖ • b) := by
  have eq : ⟪profile e,profile h⟫_ℝ = ∑ g, ‖e g‖ * ‖h g‖ := by
    simp [PiLp.inner_apply, profile, mul_comm]
  exact ⟨eq ▸ inner_eq_norm_mul_iff_real, eq ▸ inner_lt_norm_mul_iff_real⟩

/-- Rational endpoints bracket the norm contraction at 32 percent hot energy. -/
theorem hot32_factor : 8246/10000 < Real.sqrt (1-32/100) ∧
    Real.sqrt (1-32/100) < 8247/10000 := by
  have h := Real.sq_sqrt (show (0:ℝ) ≤ 1-32/100 by norm_num)
  constructor <;> nlinarith [Real.sqrt_nonneg (1-32/100)]

end Channels

section Spectrum

/-- For a truncated SVD, expand each residual row in the orthonormal right singular vectors.
Unit left singular columns then turn the sum over rows into the singular-value tail. -/
theorem svd_tail_energy {V d : ℕ} (T : Finset (Fin d)) (σ : Fin d → ℝ)
    (u : Fin V → Fin d → ℝ) (v : Fin d → E) (R : Fin V → E)
    (hv : Orthonormal ℝ v) (hu : ∀ j ∈ T, ∑ i, u i j ^ 2 = 1)
    (hR : ∀ i, R i = ∑ j ∈ T, (σ j * u i j) • v j) :
    ∑ i, ‖R i‖^2 = ∑ j ∈ T, σ j ^ 2 := by
  calc
    _ = ∑ i, ∑ j ∈ T, σ j ^ 2 * u i j ^ 2 := by
      apply sum_congr rfl
      intro i _
      rw [hR, ← real_inner_self_eq_norm_sq, hv.inner_sum]
      simp [sq, mul_mul_mul_comm]
    _ = _ := by
      rw [sum_comm]
      exact sum_congr rfl fun j hj => by rw [← mul_sum, hu j hj, mul_one]

omit [InnerProductSpace ℝ E] in
/-- The exact mean squared residual and its RMS are determined by the singular tail. -/
theorem mean_row_residual {V : ℕ} (R : Fin V → E) (tail : ℝ) (hV : 0 < V)
    (ht : ∑ i, ‖R i‖^2 = tail) :
    (∑ i, ‖R i‖^2) / V = tail / V ∧ (Real.sqrt (tail/V))^2 * V = tail := by
  have hv : (0 : ℝ) < V := by exact_mod_cast hV
  have ht' : 0 ≤ tail := ht ▸ sum_nonneg fun i _ => sq_nonneg ‖R i‖
  rw [ht, Real.sq_sqrt (div_nonneg ht' hv.le), div_mul_cancel₀ _ hv.ne']
  exact ⟨rfl, rfl⟩

/-- Ordered bands of squared singular values have ordered mean energies, without division. -/
theorem ordered_band_energy {m n : ℕ} (a : Fin m → ℝ) (b : Fin n → ℝ)
    (hab : ∀ i j, b j ≤ a i) : m * (∑ j, b j) ≤ n * (∑ i, a i) := by
  have h := sum_le_sum (s := univ) fun i _ => sum_le_sum (s := univ) fun j _ => hab i j
  simpa [← mul_sum] using h

/-- Bands 65..256, 257..2013 and 2014..2560 give a rational floor even with rounded exports.
The floor exceeds half the Frobenius energy and 0.47 in RMS row units. -/
theorem qfn_rank64_floor (F : ℝ) (a : Fin 192 → ℝ) (b : Fin 1757 → ℝ) (c : Fin 547 → ℝ)
    (hlo : 33242/100 ≤ F) (hhi : F ≤ 332422/1000) (ha : ∀ j, 7^2 ≤ a j)
    (hbc : ∀ i j, c j ≤ b i) (hr90 : F^2/10 < ∑ j, c j) :
    let tail := (∑ i, a i) + (∑ i, b i) + ∑ j, c j
    192*7^2 + (2304/547)*(33242/100)^2/10 < tail ∧
      F^2/2 < tail ∧ (47/100:ℝ)^2 < tail/248320 := by
  dsimp only
  have hA : 192*7^2 ≤ ∑ i, a i := by simpa using sum_le_sum (s := univ) fun i _ => ha i
  have hBC := ordered_band_energy b c hbc
  push_cast at hBC
  have h₁ : F^2 ≤ (332422/1000:ℝ)^2 := pow_le_pow_left₀ (by linarith) hhi 2
  have h₂ := pow_le_pow_left₀ (by norm_num : (0:ℝ) ≤ 33242/100) hlo 2
  refine ⟨?_, ?_, ?_⟩ <;> linarith

/-- A directional norm condition suffices for the RMS SVD radius to exceed a given logit. -/
theorem perpendicular_obstruction (meanSq H f z : ℝ) (hm : (47/100:ℝ)^2 < meanSq)
    (hh : 0 < f*H) (hz : z ≤ 47/100 * (f*H)) : z < Real.sqrt meanSq * (f*H) := by
  have hs := Real.sq_sqrt (show 0 ≤ meanSq by linarith)
  exact hz.trans_lt (mul_lt_mul_of_pos_right (by nlinarith [Real.sqrt_nonneg meanSq]) hh)

/-- A descending two-level squared spectrum with r90 exactly 2014 can have under 46 percent
tail at 64. The first 64 entries are 2969/64 and the remaining 2496 are one. -/
theorem r90_alone_witness :
    (1:ℚ) ≤ 2969/64 ∧ 2969+1949 < (9/10:ℚ)*5465 ∧
    (9/10:ℚ)*5465 ≤ 2969+1950 ∧ 2496/(5465:ℚ) < 46/100 := by norm_num

/-- Diagonal singular values 2 and 1, activation (1/4,-1). Dropping the second axis
leaves its upper endpoint above the incumbent. The signed nibble -8 represents it exactly. -/
theorem nibble_svd_separation :
    let h : EuclideanSpace ℝ (Fin 2) := !₂[1/4, -1]
    let hCold : EuclideanSpace ℝ (Fin 2) := !₂[0, -1]
    let incumbent : EuclideanSpace ℝ (Fin 2) := !₂[2, 0]
    let w : EuclideanSpace ℝ (Fin 2) := !₂[0, 1]
    let code : Fin 16 := 0
    let q : EuclideanSpace ℝ (Fin 2) := !₂[0, (-1/8)*((code.val:ℝ)-8)]
    let truncated : EuclideanSpace ℝ (Fin 2) := 0
    ⟪incumbent,w⟫_ℝ = 0 ∧ ‖w‖ < ‖incumbent‖ ∧ q = w ∧
      ⟪q,h⟫_ℝ + ‖w-q‖*‖h‖ < ⟪incumbent,h⟫_ℝ ∧
      ⟪incumbent,h⟫_ℝ < ⟪truncated,h⟫_ℝ + ‖w-truncated‖*‖hCold‖ := by
  norm_num [PiLp.inner_apply, EuclideanSpace.norm_eq, Fin.sum_univ_two]

end Spectrum

section Traffic

/-- Total cold weight traffic for one shadow sweep and one gather of distinct native rows. -/
def traffic (V K s m n : ℚ) : ℚ := V*(s+m) + K*n

/-- Divide the actual byte ledger by the vocabulary to obtain the amortized row law. -/
theorem effective_bytes (V K s m n : ℚ) (hv : 0 < V) :
    traffic V K s m n / V = s+m+(K/V)*n := by unfold traffic; field_simp

/-- At common bandwidth the time ratio equals the native-to-effective byte ratio. -/
theorem bandwidth_speedup (V K s m n bw : ℚ) (hv : 0 < V) (hb : 0 < bw) :
    (V*n/bw)/(traffic V K s m n/bw) = n/(s+m+(K/V)*n) := by
  rw [← effective_bytes V K s m n hv]
  field_simp

/-- Strict byte savings occur exactly below this survivor fraction. -/
theorem survivor_cap (s m n α : ℚ) (hn : 0 < n) :
    s+m+α*n < n ↔ α < 1-(s+m)/n := by
  rw [show 1-(s+m)/n = (n-(s+m))/n by field_simp, lt_div_iff₀ hn]
  constructor <;> intro h <;> linarith

/-- Exact break-even caps include the two-byte radius directory in every layout. -/
theorem format_caps :
    1-(1440+2)/(2720:ℚ) = 639/1360 ∧ 1-(1440+2)/(2100:ℚ) = 47/150 ∧
    1-(1080+2)/(2720:ℚ) = 819/1360 ∧ 1-(1080+2)/(2100:ℚ) = 509/1050 ∧
    1-(720+2)/(2720:ℚ) = 999/1360 ∧ 1-(720+2)/(2100:ℚ) = 689/1050 := by norm_num

/-- An M-position tile pays for each distinct native row once when weights are shared. -/
theorem multirow_bytes {M V : ℕ} (S : Fin M → Finset (Fin V)) (s m n : ℚ) (hv : 0 < V) :
    let U := univ.biUnion S
    traffic V U.card s m n / V = s+m+(U.card/(V:ℚ))*n := by
  apply effective_bytes
  exact_mod_cast hv

/-- A union fits between each constituent survivor count and their sum. -/
theorem multirow_union {M V : ℕ} (S : Fin M → Finset (Fin V)) :
    (∀ i, (S i).card ≤ (univ.biUnion S).card) ∧ (univ.biUnion S).card ≤ ∑ i, (S i).card :=
  ⟨fun i => card_le_card (subset_biUnion_of_mem _ (mem_univ i)), card_biUnion_le⟩

/-- With logits log(2) and zero, pruning the loser changes Z from 3 to 2 and
gives strictly positive KL from the point mass on the winner to the full softmax. -/
theorem sampling_partition (rows : Finset ℕ) (i : ℕ) (hi : i ∈ rows) (z : ℕ → ℝ) :
    (∑ j ∈ rows.erase i, Real.exp (z j)) < (∑ j ∈ rows, Real.exp (z j)) ∧
    (0:ℝ) < Real.log 2 ∧ Real.exp (Real.log 2) + Real.exp 0 = 3 ∧
    Real.exp (Real.log 2) = 2 ∧ 0 < Real.log (1 / ((2:ℝ)/3)) := by
  constructor
  · linarith [rows.sum_erase_add (fun j => Real.exp (z j)) hi, Real.exp_pos (z i)]
  refine ⟨Real.log_pos (by norm_num), ?_, Real.exp_log (by norm_num), Real.log_pos (by norm_num)⟩
  rw [Real.exp_log (by norm_num), Real.exp_zero]
  norm_num

end Traffic

end MLResearch.QFNStartupLMHeadCertifiedShadowScreen
