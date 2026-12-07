/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import Mathlib.Analysis.MeanInequalities
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.Tactic

/-!
# Lossless weight coding, expert centroids, and mixed-precision allocation

Entropy uses base-two logarithms and exact coordinate frequencies. The storage and
bandwidth ledgers count logical bytes. The rate–distortion results assume a continuous
bit rate and a common exponential distortion law.
-/

namespace MLResearch.LosslessWeightEntropyAndAllocation

open Finset Matrix

noncomputable section

/-- Change of base for the real logarithm, definitionally equal to `Real.logb`. -/
abbrev logBase (base x : ℝ) : ℝ := Real.log x / Real.log base

private theorem log_two_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)

private theorem log_four : Real.log 4 = 2 * Real.log 2 := by
  rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]
  norm_num

private theorem base_pow_log {a x : ℝ} (ha : 1 < a) (hx : 0 < x) :
    a ^ logBase a x = x := by
  rw [Real.rpow_def_of_pos (zero_lt_one.trans ha), logBase,
    mul_comm, div_mul_cancel₀ _ (Real.log_pos ha).ne', Real.exp_log hx]

/-! ## Lossless coding and bitplane splitting -/

private theorem kraft_gibbs_term {p : ℝ} (hp : 0 < p) (L : ℝ) :
    let q := (2 : ℝ) ^ (-L)
    let term := (p * (-logBase 2 p) - p * L) * Real.log 2
    term ≤ q - p ∧ (term = q - p → L = -logBase 2 p) := by
  intro q term
  have hq : 0 < q := Real.rpow_pos_of_pos (by norm_num) _
  have scaled : term = p * Real.log (q / p) := by
    rw [Real.log_div hq.ne' hp.ne', show Real.log q = -L * Real.log 2 from
      Real.log_rpow (by norm_num) _]
    dsimp only [term, logBase]
    field_simp [log_two_pos.ne']
    ring
  rw [scaled, show q - p = p * (q / p - 1) by rw [mul_sub, mul_div_cancel₀ _ hp.ne', mul_one]]
  refine ⟨mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos (div_pos hq hp)) hp.le, ?_⟩
  intro h
  have ratio : q / p = 1 := by
    by_contra different
    exact (Real.log_lt_sub_one_of_pos (div_pos hq hp) different).ne (mul_left_cancel₀ hp.ne' h)
  have equal := congrArg Real.log ((div_eq_one_iff_eq hp.ne').mp ratio)
  change Real.log ((2 : ℝ) ^ (-L)) = Real.log p at equal
  rw [Real.log_rpow (by norm_num)] at equal
  unfold logBase
  field_simp [log_two_pos.ne']
  linarith

/-- Gibbs' pointwise logarithm bound summed against the source distribution. -/
theorem entropy_le_kraft_length {n : ℕ} (p L : Fin n → ℝ) (hp : ∀ i, 0 < p i)
    (mass : ∑ i, p i = 1) (kraft : ∑ i, (2 : ℝ) ^ (-L i) ≤ 1) :
    ∑ i, p i * (-logBase 2 (p i)) ≤ ∑ i, p i * L i := by
  have h := sum_le_sum fun i (_ : i ∈ univ) => (kraft_gibbs_term (hp i) (L i)).1
  rw [← Finset.sum_mul, sum_sub_distrib, sum_sub_distrib, mass] at h
  by_contra! worse
  exact (not_lt_of_ge (h.trans (sub_nonpos.mpr kraft))) (mul_pos (sub_pos.mpr worse) log_two_pos)

/-- Ideal real lengths exhaust Kraft mass and attain the entropy exactly. -/
theorem ideal_lengths_attain_entropy {n : ℕ} (p L : Fin n → ℝ) (hp : ∀ i, 0 < p i)
    (mass : ∑ i, p i = 1) (ideal : ∀ i, L i = -logBase 2 (p i)) :
    (∑ i, (2 : ℝ) ^ (-L i)) = 1 ∧
    (∑ i, p i * (-logBase 2 (p i))) = ∑ i, p i * L i := by
  simp [ideal, base_pow_log (by norm_num : (1 : ℝ) < 2) (hp _), mass]

/-- For a positive source, the ideal lengths are the unique way to attain the
entropy bound under Kraft's inequality. -/
theorem entropy_eq_kraft_length_iff {n : ℕ} (p L : Fin n → ℝ) (hp : ∀ i, 0 < p i)
    (mass : ∑ i, p i = 1) (kraft : ∑ i, (2 : ℝ) ^ (-L i) ≤ 1) :
    (∑ i, p i * (-logBase 2 (p i))) = ∑ i, p i * L i ↔ ∀ i, L i = -logBase 2 (p i) := by
  refine ⟨fun he i => ?_, fun ideal => (ideal_lengths_attain_entropy p L hp mass ideal).2⟩
  have point := fun i (_ : i ∈ univ) => (kraft_gibbs_term (hp i) (L i)).1
  apply (kraft_gibbs_term (hp i) (L i)).2
  apply (sum_eq_sum_iff_of_le point).mp _ i (mem_univ i)
  apply le_antisymm (sum_le_sum point)
  rw [← Finset.sum_mul, sum_sub_distrib, sum_sub_distrib, he, mass, sub_self, zero_mul]
  exact sub_nonpos.mpr kraft

/-- Even allowing the empty codeword, the shorter binary words fall one short of the source count. -/
theorem no_injective_shorter_words (N : ℕ) :
    ¬ ∃ f : Fin (2 ^ N) → (Σ k : Fin N, Fin (2 ^ k.val)), Function.Injective f := by
  have count (m : ℕ) : (∑ k : Fin m, 2 ^ k.val) + 1 = 2 ^ m := by
    induction m with
    | zero => simp
    | succ m ih =>
      rw [Fin.sum_univ_castSucc]
      simp only [Fin.val_castSucc, Fin.val_last, pow_succ]
      omega
  rintro ⟨f, hf⟩
  have h := Fintype.card_le_of_injective f hf
  simp only [Fintype.card_sigma, Fintype.card_fin] at h
  have := count N
  omega

/-- With Kraft-admissible bit lengths, a shorter word forces a longer word. -/
theorem shorter_forces_longer (N : ℕ) (L : Fin (2 ^ N) → ℕ)
    (kraft : ∑ x, (2 : ℝ) ^ (-(L x : ℝ)) ≤ 1) {x₀ : Fin (2 ^ N)} (shrinks : L x₀ < N) :
    ∃ x, N < L x := by
  by_contra! h
  have allLe (x) : (2 : ℝ) ^ (-(N : ℝ)) ≤ (2 : ℝ) ^ (-(L x : ℝ)) :=
    Real.rpow_le_rpow_of_exponent_le (by norm_num) (neg_le_neg (by exact_mod_cast h x))
  have oneLt : (2 : ℝ) ^ (-(N : ℝ)) < (2 : ℝ) ^ (-(L x₀ : ℝ)) :=
    Real.rpow_lt_rpow_of_exponent_lt (by norm_num) (neg_lt_neg (by exact_mod_cast shrinks))
  have strict := sum_lt_sum (fun x (_ : x ∈ univ) => allLe x) ⟨x₀, mem_univ _, oneLt⟩
  have unit : (∑ _ : Fin (2 ^ N), (2 : ℝ) ^ (-(N : ℝ))) = 1 := by
    rw [Real.rpow_neg (by norm_num), Real.rpow_natCast]
    simp
  exact (not_lt_of_ge kraft) (unit ▸ strict)

/-- Unpack the native sign/exponent/mantissa fields, move the exponent first, then
repack the sign above the mantissa. The low field has radix `m`. -/
def exponentSplit (e m : ℕ) : Fin ((2 * e) * m) ≃ Fin e × Fin (2 * m) :=
  finProdFinEquiv.symm |>.trans (finProdFinEquiv.symm.prodCongr (Equiv.refl _))
    |>.trans ((Equiv.prodComm (Fin 2) (Fin e)).prodCongr (Equiv.refl _))
    |>.trans (Equiv.prodAssoc _ _ _) |>.trans ((Equiv.refl _).prodCongr finProdFinEquiv)

/-- The exponent occupies the middle field in the native word. The second output
packs the original sign above the unmodified mantissa. -/
theorem exponent_split_fields (e m : ℕ) (word : Fin ((2 * e) * m)) :
    (exponentSplit e m word).1.val = word.val / m % e ∧
    (exponentSplit e m word).2.val = word.val % m + m * (word.val / m / e) := ⟨rfl, rfl⟩

/-- BF16 splits into an eight-bit exponent and an eight-bit sign/mantissa field. -/
def bf16Split : Fin (2^16) ≃ Fin 256 × Fin 256 := exponentSplit 256 128

/-- E4M3FN splits into a four-bit exponent and a four-bit sign/mantissa field. -/
def fp8Split : Fin (2^8) ≃ Fin 16 × Fin 16 := exponentSplit 16 8

/-- Both BF16 round trips hold for every bit pattern. -/
theorem bf16_split_round_trips :
    Function.LeftInverse bf16Split.symm bf16Split ∧ Function.RightInverse bf16Split.symm bf16Split :=
  ⟨bf16Split.left_inv, bf16Split.right_inv⟩

/-- Both FP8 E4M3FN round trips hold for every bit pattern. -/
theorem fp8_split_round_trips :
    Function.LeftInverse fp8Split.symm fp8Split ∧ Function.RightInverse fp8Split.symm fp8Split :=
  ⟨fp8Split.left_inv, fp8Split.right_inv⟩

/-- The gross payload saving must cover the tile header. -/
theorem tile_metadata_break_even (T W Lbar Mhdr : ℝ) :
    T * Lbar + Mhdr < T * W ↔ Mhdr < T * (W - Lbar) := by
  rw [mul_sub, lt_sub_iff_add_lt, add_comm]

/-- With perfect overlap, the maximum stage time per weight equals the compressed
read time precisely when the decoder sustains the compressed read rate. -/
theorem bandwidth_decode_crossover {B ρ b R : ℝ} (hB : 0 < B) (hρ : ρ ∈ Set.Ioo 0 1)
    (hb : 0 < b) (hR : 0 < R) :
    max (ρ * b / B) (1 / R) = ρ * b / B ↔ B / (ρ * b) ≤ R := by
  rw [max_eq_left_iff, div_le_div_iff₀ hR hB, div_le_iff₀ (mul_pos hρ.1 hb)]
  simp [mul_comm]

/-! ## Peak, RMS, and lossless coordinate entropy -/

/-- Shannon entropy of a uniformly selected coordinate. Each occurrence contributes
the surprisal of its value, using the multiplicity in the vector itself. -/
def coordinateEntropy {n : ℕ} (v : Fin n → ℝ) : ℝ :=
  (∑ i, -logBase 2 ((∑ j, if v j = v i then (1 : ℝ) else 0) / n)) / n

/-- Largest absolute coordinate of a K32 block. -/
def blockPeak (v : Fin 32 → ℝ) : ℝ := univ.sup' univ_nonempty (fun i => |v i|)

/-- Root mean square over the 32 coordinates. -/
def blockRms (v : Fin 32 → ℝ) : ℝ := Real.sqrt ((1 / 32) * ∑ i, (v i)^2)

/-- The largest squared coordinate is bounded by total energy, giving the K32
peak/RMS ceiling for every nonzero block. -/
theorem k32_crest_ceiling (v : Fin 32 → ℝ) (hv : v ≠ 0) :
    (blockPeak v)^2 ≤ 32 * ((1 / 32) * ∑ i, (v i)^2) ∧
    blockPeak v / blockRms v ≤ Real.sqrt 32 := by
  obtain ⟨i, _, hi⟩ := exists_mem_eq_sup' univ_nonempty (fun i => |v i|)
  change blockPeak v = |v i| at hi
  have bound := single_le_sum (f := fun j => (v j)^2) (fun j _ => sq_nonneg (v j)) (mem_univ i)
  have sqBound : (blockPeak v)^2 ≤ 32 * ((1 / 32) * ∑ j, (v j)^2) := by
    simpa [hi] using bound
  obtain ⟨j, hj⟩ := Function.ne_iff.mp hv
  have energy := (sq_pos_of_ne_zero hj).trans_le
    (single_le_sum (f := fun k => (v k)^2) (fun k _ => sq_nonneg (v k)) (mem_univ j))
  have meanPos : 0 < (1 / 32 : ℝ) * ∑ k, (v k)^2 := by positivity
  refine ⟨sqBound, (div_le_iff₀ (Real.sqrt_pos.2 meanPos)).mpr ?_⟩
  rw [← Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 32)]
  have h := Real.sqrt_le_sqrt sqBound
  rwa [Real.sqrt_sq (hi ▸ abs_nonneg (v i))] at h

/-- A K32 block with leading coordinates 64 and `s` and thirty trailing zeros. -/
def crestBlock (s : ℝ) : Fin 32 → ℝ := Fin.cons 64 (Fin.cons s (fun _ => 0))

private theorem sum_crest_block (s : ℝ) (f : ℝ → ℝ) :
    ∑ i, f (crestBlock s i) = f 64 + f s + 30 * f 0 := by
  rw [Fin.sum_univ_succ, Fin.sum_univ_succ]
  simp [crestBlock, add_assoc]

private theorem crest_block_peak (s : ℝ) (hs : |s| ≤ 64) : blockPeak (crestBlock s) = 64 := by
  apply le_antisymm
  · apply sup'_le
    intro i _
    refine Fin.cases ?_ (fun j => Fin.cases ?_ (fun _ => ?_) j) i
    · norm_num [crestBlock]
    · exact hs
    · norm_num [crestBlock]
  · have h := le_sup' (s := (univ : Finset (Fin 32))) (f := fun i => |crestBlock s i|) (mem_univ 0)
    exact le_trans (by norm_num [crestBlock] : (64 : ℝ) ≤ |crestBlock s 0|) h

private theorem log_inverse_two_pow (k : ℕ) : logBase 2 (1 / (2 : ℝ)^k) = -(k : ℝ) := by
  simp only [logBase, one_div, Real.log_inv, Real.log_pow]
  field_simp [log_two_pos.ne']

/-- The two signed-code blocks both have peak 64, RMS 16 and crest four. Splitting
the two occurrences of 64 between opposite signs adds exactly one sixteenth of a bit. -/
theorem equal_crest_different_entropy :
    (∀ s ∈ ({64, -64} : Finset ℝ), blockPeak (crestBlock s) = 64 ∧
      blockRms (crestBlock s) = 16 ∧ blockPeak (crestBlock s) / blockRms (crestBlock s) = 4) ∧
    coordinateEntropy (crestBlock (-64)) = coordinateEntropy (crestBlock 64) + 1 / 16 ∧
    coordinateEntropy (crestBlock 64) < coordinateEntropy (crestBlock (-64)) := by
  have rms (s : ℝ) (hs : s ^ 2 = 4096) : blockRms (crestBlock s) = 16 := by
    unfold blockRms
    rw [sum_crest_block s (fun x => x ^ 2)]
    norm_num [hs, Real.sqrt_eq_iff_mul_self_eq]
  have ent (s : ℝ) :
      let count := fun a : ℝ => (if 64 = a then (1 : ℝ) else 0) +
        (if s = a then 1 else 0) + 30 * (if 0 = a then 1 else 0)
      let info := fun a => -logBase 2 (count a / 32)
      coordinateEntropy (crestBlock s) = (info 64 + info s + 30 * info 0) / 32 := by
    intro count info
    have freq (a : ℝ) : (∑ j, if crestBlock s j = a then (1 : ℝ) else 0) = count a :=
      sum_crest_block s (fun x => if x = a then 1 else 0)
    unfold coordinateEntropy
    simp_rw [freq]
    exact congrArg (· / 32) (sum_crest_block s info)
  have gap : coordinateEntropy (crestBlock (-64)) = coordinateEntropy (crestBlock 64) + 1 / 16 := by
    rw [ent (-64), ent 64]
    have h₅ := log_inverse_two_pow 5
    have h₄ := log_inverse_two_pow 4
    norm_num at h₅ h₄ ⊢
    linarith
  refine ⟨?_, gap, by linarith⟩
  intro s hs
  simp only [mem_insert, mem_singleton] at hs
  have hp := crest_block_peak s (by rcases hs with rfl | rfl <;> norm_num)
  have hr := rms s (by rcases hs with rfl | rfl <;> norm_num)
  norm_num [hp, hr]

/-! ## Native-format and active-decode ledgers -/

/-- Exact native bytes per weight in Q8_0, Q4_K, Q5_1, Q5_K and MXFP4 order. -/
theorem native_bytes_per_weight :
    (34 : ℚ) / 32 = 17 / 16 ∧ (144 : ℚ) / 256 = 9 / 16 ∧ (24 : ℚ) / 32 = 3 / 4 ∧
    (176 : ℚ) / 256 = 11 / 16 ∧ (16 + 1 : ℚ) / 32 = 17 / 32 := by norm_num

/-- QFN's nine active rows in order: GDN, routed experts, HC, vocabulary head, QSA,
shared expert, router, PLE and the input embedding. Each pair counts parameters and bytes. -/
def qfnActiveRows : List (ℕ × ℕ) :=
  [(2086510464, 2229566976), (2359296000, 1504256000), (640624640, 695132160),
   (635699200, 675430400), (617358336, 674402304), (236052480, 251166720),
   (62914560, 125829120), (32842240, 35104160), (2560, 2720)]

/-- The nine-row totals, eligible Q8_0 matrices in GDN/HC/head, and full routed bank.
The bank scales the selected ten experts to all 512 experts in each layer. -/
theorem qfn_active_and_bank_ledger :
    qfnActiveRows.length = 9 ∧ (qfnActiveRows.map Prod.fst).sum = 6671300480 ∧
    (qfnActiveRows.map Prod.snd).sum = 6190890560 ∧
    36 * (27852800 + 2 * 16711680) + 97 * 2 * 3481600 + 675430400 = 3556802560 ∧
    (43 * 30720000 + 4 * 35840000 + 39936000) / 10 * 512 = 77017907200 := by decide

/-- One FP8 byte per active routed parameter and one FP32 scale per 128×128 tile. -/
theorem deepseek_v3_routed_ledger :
    let payload := 58 * 8 * 3 * 7168 * 2048
    let scales := 58 * 8 * 3 * 56 * 16 * 4
    payload = 20434649088 ∧ scales = 4988928 ∧ payload + scales = 20439638016 := by decide

/-! ## Expert centroids and residuals -/

/-- The pointwise arithmetic mean of the expert weights. -/
def expertCentroid {E n : ℕ} (W : Fin E → Fin n → ℝ) (i : Fin n) : ℝ :=
  (1 / E) * ∑ e, W e i

private theorem sum_experts {E n : ℕ} (hE : 0 < E) (W : Fin E → Fin n → ℝ) (i : Fin n) :
    (∑ e, W e i) = E * expertCentroid W i := by
  have h : (E : ℝ) ≠ 0 := by exact_mod_cast hE.ne'
  simp [expertCentroid, h]

/-- Orthogonal decomposition of total expert energy into centroid and residual energies. -/
theorem centroid_pythagorean {E n : ℕ} (hE : 0 < E) (W : Fin E → Fin n → ℝ) :
    (∑ e, ∑ i, (W e i)^2) =
      E * (∑ i, (expertCentroid W i)^2) + ∑ e, ∑ i, (W e i - expertCentroid W i)^2 := by
  rw [sum_comm, sum_comm (f := fun e i => (W e i - expertCentroid W i)^2),
    mul_sum, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  simp_rw [sub_sq]
  simp only [sum_add_distrib, sum_sub_distrib, ← Finset.sum_mul, ← mul_sum,
    sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, sum_experts hE W i]
  ring

/-- Only the sum of ordered off-diagonal inner products is needed for the exact
mean residual energy. Individual expert pairs may have different correlations. -/
theorem mean_residual_energy {E n : ℕ} (hE : 0 < E) (W : Fin E → Fin n → ℝ)
    (σ₂ ρ : ℝ) (norms : ∀ e, ∑ i, (W e i)^2 = σ₂)
    (off : (∑ e, ∑ f ∈ univ.erase e, ∑ i, W e i * W f i) =
      (E : ℝ) * (E - 1 : ℝ) * ρ * σ₂) :
    (1 / E : ℝ) * (∑ e, ∑ i, (W e i - expertCentroid W i)^2) =
      σ₂ * (1 - ρ) * (1 - 1 / E) := by
  let gram := fun e f => ∑ i, W e i * W f i
  have total : (∑ e, ∑ f, gram e f) = E * (E - 1 : ℝ) * ρ * σ₂ + E * σ₂ := by
    calc
      _ = ∑ e, ((∑ f ∈ univ.erase e, gram e f) + gram e e) :=
        sum_congr rfl fun e _ => (sum_erase_add _ _ (mem_univ e)).symm
      _ = _ := by simp only [sum_add_distrib, gram, off, ← sq, norms, sum_const,
                              card_univ, Fintype.card_fin, nsmul_eq_mul]
  have gramSum : (∑ e, ∑ f, gram e f) = (E : ℝ)^2 * ∑ i, (expertCentroid W i)^2 := by
    calc
      _ = ∑ e, ∑ i, W e i * ∑ f, W f i := by
        apply sum_congr rfl
        intro e _
        rw [sum_comm]
        simp only [mul_sum]
      _ = ∑ i, (∑ e, W e i)^2 := by
        rw [sum_comm]
        simp only [← Finset.sum_mul, sq]
      _ = _ := by simp only [sum_experts hE W, mul_pow, mul_sum]
  have pyth := centroid_pythagorean hE W
  simp only [norms, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at pyth
  have h : (E : ℝ) ≠ 0 := by exact_mod_cast hE.ne'
  rw [gramSum] at total
  field_simp [h]
  apply mul_left_cancel₀ h
  linear_combination -total - (E : ℝ) * pyth

/-- Two experts whose sign patterns agree on the outer coordinates. -/
def signExperts : Matrix (Fin 2) (Fin 4) ℝ := !![1, 1, -1, -1; 1, -1, 1, -1]

/-- Centering these explicit experts halves the energy of each row and raises
the Shannon entropy of its coordinates from one bit to three halves. -/
theorem centering_halves_energy_increases_entropy (e : Fin 2) :
    let v := signExperts e
    let δ := fun i => v i - expertCentroid signExperts i
    (∑ i, (v i)^2) = 4 ∧ (∑ i, (δ i)^2) = 2 ∧
    coordinateEntropy v = 1 ∧ coordinateEntropy δ = 3 / 2 := by
  have h₁ := log_inverse_two_pow 1
  have h₂ := log_inverse_two_pow 2
  norm_num at h₁ h₂
  fin_cases e <;>
    simp only [coordinateEntropy, expertCentroid, Fin.sum_univ_two, Fin.sum_univ_four] <;>
    norm_num [signExperts, h₁, h₂]

/-- Any common matrix, in particular the arithmetic centroid, factors out of the
weighted expert products even when every expert has a different input vector. -/
theorem shared_centroid_mulVec {E m n : ℕ} (w : Fin E → ℝ)
    (W : Fin E → Matrix (Fin m) (Fin n) ℝ) (C : Matrix (Fin m) (Fin n) ℝ)
    (x : Fin E → Fin n → ℝ) :
    ∑ e, w e • (W e *ᵥ x e) =
      C *ᵥ (∑ e, w e • x e) + ∑ e, w e • ((W e - C) *ᵥ x e) := by
  simp only [mulVec_sum, mulVec_smul, sub_mulVec, smul_sub, sum_sub_distrib]
  abel

/-- Ten down-expert matrices shared across sixteen rows. A shared centroid adds
one dense matrix product per row while reducing the cold bytes by 1,331,200. -/
theorem ten_expert_down_ledger :
    let weights := (2560 * 640 : ℚ)
    let sourceBytes := 10 * weights * (3 / 4)
    let codedBytes := 10 * weights * (9 / 16) + weights * (34 / 32)
    sourceBytes = 12288000 ∧ codedBytes = 10956800 ∧ sourceBytes - codedBytes = 1331200 ∧
    16 * 2 * 10 * weights = 524288000 ∧ 16 * 2 * 11 * weights = 576716800 := by norm_num

/-- Equal-norm residual fraction in a cluster of size `E` at correlation `ρ`. -/
def residualFraction (E ρ : ℝ) : ℝ := (1 - ρ) * (1 - 1 / E)

private theorem four_pow_half_log {r : ℝ} (hr : 0 < r) :
    (4 : ℝ) ^ (logBase 2 r / 2) = r := by
  rw [Real.rpow_def_of_pos (by norm_num), log_four, logBase]
  convert Real.exp_log hr using 2
  field_simp [log_two_pos.ne']

/-- For a positive residual fraction, spreading the centroid cost over `u` experts
gives exact tests for both a saving and an increase in modeled bits. -/
theorem centroid_rate_comparison {u r : ℝ} (bc : ℝ) (hu : 0 < u) (hr : 0 < r) :
    (bc < u * (-(1 / 2) * logBase 2 r) ↔ r < (4 : ℝ) ^ (-bc / u)) ∧
    (u * (-(1 / 2) * logBase 2 r) < bc ↔ (4 : ℝ) ^ (-bc / u) < r) := by
  have first : r < (4 : ℝ) ^ (-bc / u) ↔ logBase 2 r / 2 < -bc / u := by
    calc
      _ ↔ (4 : ℝ) ^ (logBase 2 r / 2) < (4 : ℝ) ^ (-bc / u) := by rw [four_pow_half_log hr]
      _ ↔ _ := Real.rpow_lt_rpow_left_iff (by norm_num)
  have second : (4 : ℝ) ^ (-bc / u) < r ↔ -bc / u < logBase 2 r / 2 := by
    calc
      _ ↔ (4 : ℝ) ^ (-bc / u) < (4 : ℝ) ^ (logBase 2 r / 2) := by rw [four_pow_half_log hr]
      _ ↔ _ := Real.rpow_lt_rpow_left_iff (by norm_num)
  rw [first, second, lt_div_iff₀ hu, div_lt_iff₀ hu]
  constructor <;> constructor <;> intro h <;> linarith

/-- Bank storage amortizes one centroid over the whole cluster. Cold reads amortize
it over the selected experts, using the same residual fraction in both comparisons. -/
theorem storage_and_cold_break_even {E k : ℕ} (hE : 0 < E) (hk : 0 < k) (bc ρ : ℝ)
    (hr : 0 < residualFraction E ρ) :
    let r := residualFraction E ρ
    (bc < E * (-(1 / 2) * logBase 2 r) ↔ r < (4 : ℝ) ^ (-bc / E)) ∧
    (bc < k * (-(1 / 2) * logBase 2 r) ↔ r < (4 : ℝ) ^ (-bc / k)) :=
  ⟨(centroid_rate_comparison bc (by exact_mod_cast hE) hr).1,
   (centroid_rate_comparison bc (by exact_mod_cast hk) hr).1⟩

/-- At 512 experts and 8.5 centroid bits per parameter, zero correlation strictly
increases storage. A cold saving on ten experts requires correlation above 0.69. -/
theorem qfn_centroid_correlation_thresholds :
    512 * (-(1 / 2) * logBase 2 (residualFraction 512 0)) < 17 / 2 ∧
    ∀ ρ : ℝ, 0 < residualFraction 512 ρ →
      17 / 2 < 10 * (-(1 / 2) * logBase 2 (residualFraction 512 ρ)) → 69 / 100 < ρ := by
  constructor
  · apply (centroid_rate_comparison (17 / 2) (by norm_num : (0 : ℝ) < 512)
      (by norm_num [residualFraction] : 0 < residualFraction 512 0)).2.mpr
    calc
      _ < (4 : ℝ) ^ (-(1 / 64 : ℝ)) := Real.rpow_lt_rpow_of_exponent_lt (by norm_num) (by norm_num)
      _ < _ := by
        apply lt_of_pow_lt_pow_left₀ 64 (by norm_num [residualFraction])
        rw [← Real.rpow_mul_natCast (by norm_num : (0 : ℝ) ≤ 4)]
        norm_num [residualFraction]
  · intro ρ hr saves
    have h := (centroid_rate_comparison (17 / 2) (by norm_num : (0 : ℝ) < 10) hr).1.mp saves
    have threshold : (4 : ℝ) ^ (-(17 / 2 : ℝ) / 10) < residualFraction 512 (69 / 100) := by
      apply lt_of_pow_lt_pow_left₀ 20 (by norm_num [residualFraction])
      rw [← Real.rpow_mul_natCast (by norm_num : (0 : ℝ) ≤ 4)]
      norm_num [residualFraction]
    have := h.trans threshold
    unfold residualFraction at this
    linarith

/-! ## Whole-model mixed-precision allocation -/

/-- Total number of modeled parameters across components. -/
def totalParams {C : ℕ} (N : Fin C → ℝ) : ℝ := ∑ c, N c

/-- Total bits at continuous component rates `b`. -/
def allocatedBits {C : ℕ} (N b : Fin C → ℝ) : ℝ := ∑ c, N c * b c

/-- Additive distortion under the common exponential distortion–rate law. -/
def distortion {C : ℕ} (S b : Fin C → ℝ) : ℝ := ∑ c, S c * (4 : ℝ) ^ (-b c)

/-- Parameter-weighted geometric mean of the sensitivities per parameter. -/
def gMean {C : ℕ} (N S : Fin C → ℝ) : ℝ :=
  ∏ c, (S c / N c) ^ (N c / totalParams N)

/-- Optimal continuous component rates at mean rate `r`. -/
def optimalBits {C : ℕ} (N S : Fin C → ℝ) (r : ℝ) (c : Fin C) : ℝ :=
  r + (1 / 2) * logBase 2 (S c / (N c * gMean N S))

private theorem total_params_pos {C : ℕ} (hC : 0 < C) {N : Fin C → ℝ} (hN : ∀ c, 0 < N c) :
    0 < totalParams N :=
  sum_pos' (fun c _ => (hN c).le) ⟨⟨0, hC⟩, mem_univ _, hN _⟩

private theorem allocation_amgm {C : ℕ} (hC : 0 < C) (N S b : Fin C → ℝ) (r : ℝ)
    (hN : ∀ c, 0 < N c) (hS : ∀ c, 0 < S c)
    (budget : allocatedBits N b = totalParams N * r) :
    totalParams N * (gMean N S * (4 : ℝ) ^ (-r)) ≤ distortion S b ∧
    (distortion S b = totalParams N * (gMean N S * (4 : ℝ) ^ (-r)) ↔
      ∀ c, S c / N c * (4 : ℝ) ^ (-b c) = gMean N S * (4 : ℝ) ^ (-r)) := by
  let t := totalParams N
  let w := fun c => N c / t
  let d := fun c => S c / N c * (4 : ℝ) ^ (-b c)
  have ht : 0 < t := total_params_pos hC hN
  have hw (c) : 0 < w c := div_pos (hN c) ht
  have hd (c) : 0 ≤ d c := mul_nonneg (div_pos (hS c) (hN c)).le (by positivity)
  have mass : ∑ c, w c = 1 := by
    change (∑ c, N c / t) = 1
    rw [← sum_div]
    exact div_self ht.ne'
  have exponent : ∑ c, -b c * w c = -r := by
    calc
      _ = -(allocatedBits N b) / t := by
        simp only [allocatedBits, w, sum_div, ← sum_neg_distrib]
        exact sum_congr rfl fun c _ => by ring
      _ = -r := by rw [budget]; change -(t * r) / t = -r; field_simp
  have product : ∏ c, (d c) ^ (w c) = gMean N S * (4 : ℝ) ^ (-r) := by
    have factor (c) : d c ^ w c =
        (S c / N c) ^ w c * (4 : ℝ) ^ (-b c * w c) := by
      rw [Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 4)]
      exact Real.mul_rpow (div_pos (hS c) (hN c)).le (by positivity)
    simp only [factor, prod_mul_distrib,
      ← Real.rpow_sum_of_pos (by norm_num : (0 : ℝ) < 4), exponent]
    rfl
  have arithmetic : ∑ c, w c * d c = distortion S b / t := by
    rw [distortion, sum_div]
    apply sum_congr rfl
    intro c _
    dsimp only [w, d]
    field_simp [(hN c).ne']
  have lower := Real.geom_mean_le_arith_mean_weighted univ w d (fun c _ => (hw c).le)
    mass (fun c _ => hd c)
  rw [product, arithmetic, le_div_iff₀ ht, mul_comm] at lower
  refine ⟨lower, ?_⟩
  have equality := Real.geom_mean_eq_arith_mean_weighted_iff_of_pos' univ w d
    (fun c _ => hw c) mass (fun c _ => hd c)
  constructor
  · intro h
    have means : (∏ c, d c ^ w c) = ∑ c, w c * d c := by
      rw [product, arithmetic, h]
      exact (mul_div_cancel_left₀ _ ht.ne').symm
    intro c
    exact ((equality.mp means) c (mem_univ _)).trans (means.symm.trans product)
  · intro h
    have fixed : ∑ c, w c * d c = gMean N S * (4 : ℝ) ^ (-r) := by
      simp only [d, h, ← Finset.sum_mul, mass, one_mul]
    rw [arithmetic, div_eq_iff ht.ne'] at fixed
    exact fixed.trans (mul_comm _ _)

/-- Sharp weighted AM–GM distortion floor at any allocation satisfying the bit budget. -/
theorem weighted_allocation_lower_bound {C : ℕ} (hC : 0 < C) (N S b : Fin C → ℝ) (r : ℝ)
    (hN : ∀ c, 0 < N c) (hS : ∀ c, 0 < S c)
    (budget : allocatedBits N b = totalParams N * r) :
    totalParams N * gMean N S * (4 : ℝ) ^ (-r) ≤ distortion S b := by
  simpa only [mul_assoc] using (allocation_amgm hC N S b r hN hS budget).1

/-- Equality holds exactly when all component distortions per parameter are equal
to the weighted geometric mean times the common rate factor. -/
theorem allocation_equality_iff {C : ℕ} (hC : 0 < C) (N S b : Fin C → ℝ) (r : ℝ)
    (hN : ∀ c, 0 < N c) (hS : ∀ c, 0 < S c)
    (budget : allocatedBits N b = totalParams N * r) :
    distortion S b = totalParams N * gMean N S * (4 : ℝ) ^ (-r) ↔
    ∀ c, S c / N c * (4 : ℝ) ^ (-b c) = gMean N S * (4 : ℝ) ^ (-r) := by
  simpa only [mul_assoc] using (allocation_amgm hC N S b r hN hS budget).2

/-- The logarithmic allocation spends the full budget, equalizes every component's
distortion per parameter, and attains the sharp whole-model distortion floor. -/
theorem optimal_allocation_attains {C : ℕ} (hC : 0 < C) (N S : Fin C → ℝ) (r : ℝ)
    (hN : ∀ c, 0 < N c) (hS : ∀ c, 0 < S c) :
    allocatedBits N (optimalBits N S r) = totalParams N * r ∧
    (∀ c, S c / N c * (4 : ℝ) ^ (-optimalBits N S r c) = gMean N S * (4 : ℝ) ^ (-r)) ∧
    distortion S (optimalBits N S r) = totalParams N * gMean N S * (4 : ℝ) ^ (-r) := by
  let t := totalParams N
  let g := gMean N S
  let a := fun c => S c / N c
  have ha (c) : 0 < a c := div_pos (hS c) (hN c)
  have ht : 0 < t := total_params_pos hC hN
  have hg : 0 < g := prod_pos fun c _ => Real.rpow_pos_of_pos (ha c) _
  have logG : Real.log g * t = ∑ c, N c * Real.log (a c) := by
    change Real.log (∏ c, a c ^ (N c / t)) * t = _
    rw [Real.log_prod fun c _ => (Real.rpow_pos_of_pos (ha c) _).ne', Finset.sum_mul]
    apply sum_congr rfl
    intro c _
    rw [Real.log_rpow (ha c)]
    field_simp
  have bits (c) : N c * optimalBits N S r c =
      N c * r + (N c * Real.log (a c) - N c * Real.log g) / (2 * Real.log 2) := by
    change N c * (r + 1 / 2 * (Real.log (S c / (N c * g)) / Real.log 2)) = _
    rw [← div_div, Real.log_div (ha c).ne' hg.ne']
    ring
  have budget : allocatedBits N (optimalBits N S r) = totalParams N * r := by
    simp only [allocatedBits, bits, sum_add_distrib, ← sum_div, sum_sub_distrib, ← Finset.sum_mul]
    rw [← logG, mul_comm (Real.log g)]
    change t * r + (t * Real.log g - t * Real.log g) / _ = t * r
    ring
  have equalized (c) : a c * (4 : ℝ) ^ (-optimalBits N S r c) = g * (4 : ℝ) ^ (-r) := by
    have pos := div_pos (ha c) hg
    have exponent : -optimalBits N S r c = -r + -(logBase 2 (a c / g) / 2) := by
      dsimp only [optimalBits, a, g]
      rw [div_div (S c) (N c) (gMean N S)]
      ring
    rw [exponent, Real.rpow_add (by norm_num),
      Real.rpow_neg (by norm_num : (0 : ℝ) ≤ 4) (logBase 2 (a c / g) / 2),
      four_pow_half_log pos]
    field_simp [(ha c).ne', hg.ne']
  exact ⟨budget, equalized, (allocation_equality_iff hC N S _ r hN hS budget).mpr equalized⟩

/-- The explicit optimum strictly improves an equal-budget baseline exactly when
some component misses the common distortion per parameter. -/
theorem optimal_strict_improvement_iff {C : ℕ} (hC : 0 < C) (N S b : Fin C → ℝ) (r : ℝ)
    (hN : ∀ c, 0 < N c) (hS : ∀ c, 0 < S c)
    (budget : allocatedBits N b = totalParams N * r) :
    distortion S (optimalBits N S r) < distortion S b ↔
      ∃ c, S c / N c * (4 : ℝ) ^ (-b c) ≠ gMean N S * (4 : ℝ) ^ (-r) := by
  rw [(optimal_allocation_attains hC N S r hN hS).2.2,
    lt_iff_le_and_ne, and_iff_right (weighted_allocation_lower_bound hC N S b r hN hS budget),
    ne_comm, ne_eq, allocation_equality_iff hC N S b r hN hS budget]
  exact Classical.not_forall

/-- At the baseline distortion, a uniform downward shift of the optimal rates
saves exactly the stated total bits and bytes. -/
theorem iso_distortion_byte_saving {C : ℕ} (hC : 0 < C) (N S b : Fin C → ℝ) (r g : ℝ)
    (hN : ∀ c, 0 < N c) (hS : ∀ c, 0 < S c) (hg : 1 ≤ g)
    (budget : allocatedBits N b = totalParams N * r)
    (gain : distortion S b = g * distortion S (optimalBits N S r)) :
    let iso := fun c => optimalBits N S r c - logBase 4 g
    distortion S iso = distortion S b ∧
    allocatedBits N b - allocatedBits N iso = totalParams N * logBase 4 g ∧
    allocatedBits N b / 8 - allocatedBits N iso / 8 = totalParams N * logBase 4 g / 8 ∧
    0 ≤ totalParams N * logBase 4 g / 8 := by
  intro iso
  have optBudget := (optimal_allocation_attains hC N S r hN hS).1
  have cost : allocatedBits N iso = allocatedBits N (optimalBits N S r) - totalParams N * logBase 4 g := by
    simp only [allocatedBits, iso, mul_sub, sum_sub_distrib, ← Finset.sum_mul, totalParams]
  have same (c) : (4 : ℝ) ^ (-iso c) = (4 : ℝ) ^ (-optimalBits N S r c) * g := by
    rw [show -iso c = -optimalBits N S r c + logBase 4 g by dsimp [iso]; ring,
      Real.rpow_add (by norm_num), base_pow_log (by norm_num) (zero_lt_one.trans_le hg)]
  refine ⟨?_, by rw [budget, cost, optBudget]; ring, by rw [budget, cost, optBudget]; ring, ?_⟩
  · rw [gain]
    simp only [distortion, same, ← mul_assoc, ← Finset.sum_mul]
    apply mul_comm
  · exact div_nonneg (mul_nonneg (total_params_pos hC hN).le
      (div_nonneg (Real.log_nonneg hg) (Real.log_pos (by norm_num : (1 : ℝ) < 4)).le)) (by norm_num)

end

end MLResearch.LosslessWeightEntropyAndAllocation
