/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.CanonicalDecodeDAGAndExactMoE
import Mathlib.Data.Fin.Tuple.Sort
import Mathlib.Analysis.Real.Sqrt

/-! # Track 71. Gain folds, block order statistics and cancellation
Rows act by finite real sums. A permutation maps a new lane to its old lane.
Binary32 witnesses use the repository's rational ties-to-even model. -/

namespace MLResearch.QFNStartupGainFoldAndMonomialPrecond

open Finset
noncomputable section

variable {ι : Type*} [Fintype ι]

/-- One output row of a linear projection. -/
def dot (w x : ι → ℝ) := ∑ j, w j * x j

/-! ## A. Static gains and input-dependent gates -/

/-- The gain moves into every output row even when the gate depends on this token. -/
theorem gdn_gain_fold (w g γ x : ι → ℝ) :
    dot w (fun j => g j * (γ j * x j)) = dot (fun j => w j * γ j) (fun j => g j * x j) := by
  unfold dot
  apply sum_congr rfl
  intro j _
  ring

/-- Arithmetic count for the explicit gain pass through the GDN value heads. -/
theorem gdn_gain_count : 48 * 128 = 6144 ∧ 36 * 6144 = 221184 := by decide

/-- Reindex both operands of the gate and compensate the diagonal in the output columns. -/
theorem monomial_gate (w g x d : ι → ℝ) (p : Equiv.Perm ι) (hd : ∀ j, 0 < d j) :
    dot w (fun j => g j * x j) =
      dot (fun j => w (p j) / d j) (fun j => g (p j) * (d j * x (p j))) := by
  unfold dot
  rw [← Equiv.sum_comp p (fun j => w j * (g j * x j))]
  apply sum_congr rfl
  intro j _
  field_simp [(hd j).ne']

/-- The normalized two-channel Walsh-Hadamard transform. -/
def had (x : ℝ × ℝ) : ℝ × ℝ :=
  ((x.1 + x.2) / Real.sqrt 2, (x.1 - x.2) / Real.sqrt 2)

/-- The dense transform preserves squared length but fails the co-transformed gate
law and the fixed-gate law for gate and signal both equal to the first coordinate vector. -/
theorem hadamard_gate_witness :
    (∀ x : ℝ × ℝ, (had x).1 ^ 2 + (had x).2 ^ 2 = x.1 ^ 2 + x.2 ^ 2) ∧
    had ((1, 0) * (1, 0)) ≠ had (1, 0) * had (1, 0) ∧
    had ((1, 0) * (1, 0)) ≠ (1, 0) * had (1, 0) ∧
    (had (1, 0)).1 ≠ 0 ∧ (had (1, 0)).2 ≠ 0 := by
  have h := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)
  have hp : 0 < Real.sqrt 2 := by positivity
  constructor
  · intro x
    simp only [had, div_pow, h]
    ring
  refine ⟨?_, ?_, by simp [had, hp.ne'], by simp [had, hp.ne']⟩
  · intro he
    have he' := congrArg Prod.fst he
    simp [had] at he'
  · intro he
    have he' := congrArg Prod.snd he
    simp [had] at he'

/-- At each of 96 sites both projections consume the same branch-normalized
coordinates. Downstream read and write gates may be arbitrary functions. -/
theorem hc_site_folds {n : ℕ}
    (down inj γ x : Fin 96 → Fin 4 × Fin n → ℝ) (site : Fin 96) :
    let applyGain := fun j => γ site j * x site j
    (dot (down site) applyGain, dot (inj site) applyGain) =
      (dot (fun j => down site j * γ site j) (x site),
       dot (fun j => inj site j * γ site j) (x site)) := by
  simp [dot, mul_assoc]

/-- At entrance each branch receives the same normalized embedding. Column sums of
the gain-folded blocks implement the collapsed projection for any output row. -/
theorem entrance_collapse (w γ : Fin 4 → ι → ℝ) (e : ι → ℝ) :
    (∑ b, dot (w b) (fun j => γ b j * e j)) =
      dot (fun j => ∑ b, w b j * γ b j) e := by
  simp only [dot, sum_mul, mul_assoc]
  exact sum_comm

/-- Joint down/inject FP32 payload in bytes for the two entrance layouts. -/
theorem entrance_bytes :
    (320 + 4) * 10240 * 4 = 13271040 ∧ (320 + 4) * 2560 * 4 = 3317760 ∧
    13271040 = 4 * 3317760 := by decide

/-! ## B. Balancing and the cost of a full K32 fold -/

/-- The sum of the rescaled activation and weight magnitudes in one channel. -/
def scaleCost (a w d : ℝ) := a * d + w / d

/-- The product of activation and weight scales survives reciprocal rescaling. -/
theorem coupled_product (a w : ℝ) {d : ℝ} (hd : 0 < d) :
    (a * d) * (w / d) = a * w := by field_simp

/-- AM–GM in the two rescaled magnitudes, with an explicit square certificate. -/
theorem balance_lower {a w d : ℝ} (ha : 0 < a) (hw : 0 < w) (hd : 0 < d) :
    2 * Real.sqrt (a * w) ≤ scaleCost a w d := by
  have hs := Real.sq_sqrt (mul_pos ha hw).le
  have h := sq_nonneg (a * d - Real.sqrt (a * w))
  unfold scaleCost
  apply le_of_mul_le_mul_right (a := a * d) _ (mul_pos ha hd)
  field_simp
  nlinarith

/-- The unique positive minimizer equalizes the two magnitudes. -/
theorem balance_equality {a w d : ℝ} (ha : 0 < a) (hw : 0 < w) (hd : 0 < d) :
    scaleCost a w d = 2 * Real.sqrt (a * w) ↔ d = Real.sqrt (w / a) := by
  have hr := Real.sq_sqrt (div_pos hw ha).le
  have hm : Real.sqrt (a * w) = a * Real.sqrt (w / a) := by
    rw [Real.sqrt_mul ha.le, Real.sqrt_div hw.le]
    field_simp
    nlinarith [Real.sq_sqrt ha.le]
  rw [hm, scaleCost]
  constructor
  · intro he
    field_simp at he hr
    have hz : a * (d - Real.sqrt (w / a)) ^ 2 = 0 := by nlinarith
    rcases mul_eq_zero.mp hz with h | h
    · exact (ha.ne' h).elim
    · nlinarith
  · rintro rfl
    field_simp at hr ⊢
    nlinarith

/-- A pure gain imbalance splits equally in logarithmic scale. -/
theorem pure_gain_split {γ : ℝ} (h : 0 < γ) :
    scaleCost 1 γ (Real.sqrt γ) = 2 * Real.sqrt γ := by
  simpa using (balance_equality zero_lt_one h (Real.sqrt_pos.2 h)).2 (by simp)

/-- Lane zero carries the spike. All other lanes have unit magnitude. -/
def singleSpike (m : ℝ) (j : Fin 32) := if j = 0 then m else 1

/-- Largest magnitude of a nonempty finite set of nonnegative scales. -/
def peak {n : ℕ} [NeZero n] (s : Fin n → ℝ) := univ.sup' univ_nonempty s

/-- A full column fold changes the shared ideal absmax/127 step by exactly m. -/
theorem spike_step {m : ℝ} (hm : 1 ≤ m) :
    peak (singleSpike m) / 127 = m * (peak (fun _ : Fin 32 => (1 : ℝ)) / 127) := by
  have h : peak (singleSpike m) = m := le_antisymm
    (sup'_le _ _ fun j _ => by by_cases hj : j = 0 <;> simp [singleSpike, hj, hm])
    (calc m = singleSpike m 0 := by simp [singleSpike]
         _ ≤ _ := le_sup' (s := univ) (singleSpike m) (mem_univ 0))
  rw [h]
  simp [peak, div_eq_mul_inv]

/-- The sum of the 31 quiet-lane half-step squared radii scales by m squared. -/
theorem quiet_lane_budget {m : ℝ} (hm : 1 ≤ m) :
    (∑ _j ∈ (univ.erase (0 : Fin 32)), (peak (singleSpike m) / 127 / 2) ^ 2) =
      m ^ 2 * (31 * (1 / 127 / 2 : ℝ) ^ 2) := by
  rw [spike_step hm]
  simp [peak, card_erase_of_mem]
  ring

/-- On the real-scale nearest grid the baseline quiet weight is exact. At the
observed spike 107/8 it rounds to code nine, with a positive squared residual. -/
theorem quiet_lane_realized :
    let step : ℚ := (107/8)/127
    ⌊1 / (1/127 : ℚ) + 1/2⌋ = 127 ∧ (127 * (1/127 : ℚ) - 1)^2 = 0 ∧
    ⌊1 / step + 1/2⌋ = 9 ∧ 31 * (9 * step - 1)^2 = 31 * (53/1016 : ℚ)^2 := by
  decide +kernel

/-! ## C. Order statistics of block maxima -/

variable {G B : ℕ} [NeZero B]

/-- Row-major block maximum for an arbitrary permutation of equally wide blocks. -/
def blockMax (s : Fin (G * B) → ℝ) (p : Equiv.Perm (Fin (G * B))) (g : Fin G) :=
  peak (fun j : Fin B => s (p (finProdFinEquiv (g, j))))

/-- The final lane in a positive-width block. -/
def lastLane (b : ℕ) [NeZero b] : Fin b := ⟨b - 1, Nat.sub_lt (NeZero.pos b) (by decide)⟩

/-- Every lane is below its enclosing block maximum. -/
theorem lane_le_max (s : Fin (G * B) → ℝ) (p : Equiv.Perm _) (g : Fin G) (j : Fin B) :
    s (p (finProdFinEquiv (g, j))) ≤ blockMax s p g :=
  le_sup' (fun k : Fin B => s (p (finProdFinEquiv (g, k)))) (mem_univ j)

/-- In sorted order the final lane attains the block maximum, including tied peaks. -/
theorem sorted_endpoint (s : Fin (G * B) → ℝ) (g : Fin G) :
    blockMax s (Tuple.sort s) g = s (Tuple.sort s (finProdFinEquiv (g, lastLane B))) := by
  apply le_antisymm _ (lane_le_max ..)
  unfold blockMax peak
  apply sup'_le univ_nonempty
  intro j _
  apply Tuple.monotone_sort s
  change j.val + B * g.val ≤ (B - 1) + B * g.val
  have := j.isLt
  omega

/-- A set of blocks below threshold injects all its lanes into the sublevel set
of any reordered copy of the same scales. -/
theorem block_capacity (s : Fin (G * B) → ℝ) (p σ : Equiv.Perm _)
    (u : Finset (Fin G)) (t : ℝ) (h : ∀ g ∈ u, blockMax s p g ≤ t) :
    u.card * B ≤ (univ.filter fun i => s (σ i) ≤ t).card := by
  let e := (finProdFinEquiv.trans p).trans σ.symm
  have H := card_le_card_of_injOn (s := u ×ˢ (univ : Finset (Fin B)))
    (t := univ.filter fun i => s (σ i) ≤ t) e (fun x hx => by
      apply mem_filter.mpr
      refine ⟨mem_univ _, ?_⟩
      simpa [e] using (lane_le_max s p x.1 x.2).trans (h _ (mem_product.mp hx).1))
    e.injective.injOn
  simpa using H

/-- The k-th smallest maximum dominates sorted lane (k+1)B-1 (zero-based k). -/
theorem ranked_max_bound (s : Fin (G * B) → ℝ) (p : Equiv.Perm _) (k : Fin G) :
    blockMax s (Tuple.sort s) k ≤ blockMax s p (Tuple.sort (blockMax s p) k) := by
  let m := blockMax s p
  let σ := Tuple.sort m
  let u := (Iic k).map σ.toEmbedding
  have H := block_capacity s p (Tuple.sort s) u (m (σ k)) (by
    intro g hg
    obtain ⟨i, hi, rfl⟩ := mem_map.mp hg
    exact Tuple.monotone_sort m (mem_Iic.mp hi))
  rw [show u.card = k.val + 1 by simp [u, Fin.card_Iic]] at H
  rw [sorted_endpoint]
  apply (Tuple.lt_card_le_iff_apply_le_of_monotone (Tuple.monotone_sort s)).mp
  change B - 1 + B * k.val < _
  apply lt_of_lt_of_le _ H
  rw [Nat.succ_mul, Nat.mul_comm k.val B]
  have := NeZero.pos B
  omega

/-- One sorted layout globally minimizes every nondecreasing separable peak cost
on nonnegative scales, against every permutation of all G times B channels. -/
theorem global_monotone_cost (s : Fin (G * B) → ℝ) (hs : ∀ i, 0 ≤ s i)
    (φ : ℝ → ℝ) (hφ : MonotoneOn φ (Set.Ici 0)) (p : Equiv.Perm _) :
    (∑ g, φ (blockMax s (Tuple.sort s) g)) ≤ ∑ g, φ (blockMax s p g) := by
  let m := blockMax s p
  calc
    _ ≤ ∑ k, φ (m (Tuple.sort m k)) := by
      apply sum_le_sum
      intro k _
      have h := ranked_max_bound s p k
      have hn : 0 ≤ blockMax s (Tuple.sort s) k := by rw [sorted_endpoint]; apply hs
      exact hφ hn (hn.trans h) h
    _ = _ := Equiv.sum_comp (Tuple.sort m) (φ ∘ m)

/-- In particular sorting simultaneously minimizes the sum and sum of squares. -/
theorem global_linear_quadratic (s : Fin (G * B) → ℝ) (hs : ∀ i, 0 ≤ s i)
    (p : Equiv.Perm _) :
    (∑ g, blockMax s (Tuple.sort s) g) ≤ (∑ g, blockMax s p g) ∧
    (∑ g, blockMax s (Tuple.sort s) g ^ 2) ≤ ∑ g, blockMax s p g ^ 2 :=
  ⟨global_monotone_cost s hs id (fun _ _ _ _ h => h) p,
   global_monotone_cost s hs (· ^ 2) (fun _ hx _ _ h => pow_le_pow_left₀ hx h 2) p⟩

/-- Transposing a 32 by 32 layout collects its 32 spikes into one block. The two
costs give a factor of 32 on zero background and on excess above any flat floor. -/
theorem packed_spike_costs {q m : ℝ} (hm : q ≤ m) :
    let flat := @finProdFinEquiv 32 32
    let s := fun i => if (flat.symm i).2 = 0 then m else q
    let p := (flat.symm.trans (Equiv.prodComm _ _)).trans flat
    let cost := fun π => ∑ g, (blockMax (G := 32) (B := 32) s π g)^2
    cost (Equiv.refl _) = 32 * m^2 ∧ cost p = m^2 + 31 * q^2 ∧
    cost (Equiv.refl _) - 32*q^2 = 32 * (cost p - 32*q^2) := by
  intro flat s p cost
  have sc (g : Fin 32) : blockMax s (Equiv.refl _) g = m := by
    apply le_antisymm
    · unfold blockMax peak
      apply sup'_le univ_nonempty
      intro j _
      change (if (flat.symm (flat (g,j))).2 = 0 then m else q) ≤ m
      by_cases hj : j = 0 <;> simp [hj, hm]
    · simpa [s, flat] using lane_le_max s (Equiv.refl _) g (0 : Fin 32)
  have pk (g : Fin 32) : blockMax s p g = if g = 0 then m else q := by
    unfold blockMax peak
    apply sup'_eq_of_forall univ_nonempty
    intro j _
    simp [s, p, flat]
  have ha : cost (Equiv.refl _) = 32 * m^2 := by simp [cost, sc]
  have hb : cost p = m^2 + 31 * q^2 := by
    unfold cost
    simp_rw [pk, apply_ite (fun x : ℝ => x ^ 2)]
    rw [sum_ite]
    simp [card_erase_of_mem, filter_ne', filter_eq']
  exact ⟨ha, hb, by rw [ha, hb]; ring⟩

/-! ## D. Signal cancellation, independent errors and finite precision -/

/-- The compensated row and reindexed, scaled activation have the original dot product. -/
theorem monomial_signal (w y d : ι → ℝ) (p : Equiv.Perm ι) (hd : ∀ j, 0 < d j) :
    dot (fun j => w (p j) / d j) (fun j => d j * y (p j)) = dot w y := by
  simpa using (monomial_gate w (fun _ => 1) y d p hd).symm

/-- The output squared Euclidean norm survives every such reparameterization. -/
theorem signal_power_invariant {o : Type*} [Fintype o] (w : o → ι → ℝ)
    (y d : ι → ℝ) (p : Equiv.Perm ι) (hd : ∀ j, 0 < d j) :
    (∑ r, dot (fun j => w r (p j) / d j) (fun j => d j * y (p j)) ^ 2) =
      ∑ r, dot (w r) y ^ 2 := by simp_rw [monomial_signal _ _ _ p hd]

/-- The L31 held-out prefill signal stretch rounded to three decimals. -/
def c31 : ℝ := 23 / 125

/-- Two unit columns with inner product c31² - 1. -/
def headRow (r j : Fin 2) : ℝ :=
  (![![1, c31^2 - 1], ![0, Real.sqrt (1 - (c31^2 - 1)^2)]] : Fin 2 → Fin 2 → ℝ) r j

/-- Squared Euclidean length in the output plane. -/
def energy (v : Fin 2 → ℝ) := v 0 ^ 2 + v 1 ^ 2

/-- Both heads have exactly the same unit column norm. -/
theorem unit_columns (j : Fin 2) : energy (fun r => headRow r j) = 1 := by
  fin_cases j <;> norm_num [energy, headRow, c31, div_pow, Real.sq_sqrt]

/-- Equal head signals interfere destructively with exactly the specified relative norm. -/
theorem signal_stretch :
    Real.sqrt (energy (fun r => dot (headRow r) (fun _ => 1)) / 2) = c31 ∧
    energy (fun r => dot (headRow r) (fun _ => 1)) = 2 * c31^2 := by
  have h : energy (fun r => dot (headRow r) (fun _ => 1)) = 2 * c31^2 := by
    norm_num [energy, dot, Fin.sum_univ_two, headRow, c31, div_pow, Real.sq_sqrt]
  refine ⟨?_, h⟩
  rw [h, mul_div_cancel_left₀ _ (by norm_num : (2 : ℝ) ≠ 0)]
  exact Real.sqrt_sq (by norm_num [c31])

/-- Mean squared output over independent equiprobable head signs; simultaneous
sign reversal duplicates each of the two energies in the four-outcome average. -/
def noisePower (w : Fin 2 → Fin 2 → ℝ) (a b : ℝ) :=
  (energy (fun r => dot (w r) ![a, b]) + energy (fun r => dot (w r) ![a, -b])) / 2

/-- Independent centered sign errors remove the cross term exactly. -/
theorem independent_power (w : Fin 2 → Fin 2 → ℝ) (a b : ℝ) :
    noisePower w a b =
      a^2 * energy (fun r => w r 0) + b^2 * energy (fun r => w r 1) := by
  simp [noisePower, energy, dot, Fin.sum_univ_two]
  ring

/-- Independent relative head errors have exact output RMS gain 1/c31 in all
gauges. For equal absolute error variances in the new lanes, relative squared
gain is at least 1/c31², with equality at equal diagonal entries. -/
theorem monomial_noise_floor (p : Equiv.Perm (Fin 2)) (d : Fin 2 → ℝ)
    (hd : ∀ j, 0 < d j) (ε : ℝ) :
    let w := fun r j => headRow r (p j) / d j
    let signal := energy (fun r => dot (w r) d)
    noisePower w (ε * d 0) (ε * d 1) / signal = (ε / c31)^2 ∧
    1 / c31^2 ≤ (noisePower w 1 1 / signal) * (energy d / 2) := by
  intro w signal
  have col (j : Fin 2) : energy (fun r => w r j) = 1 / (d j)^2 := by
    simpa only [energy, w, div_pow, ← add_div] using
      congrArg (· / (d j)^2) (unit_columns (p j))
  have sig : signal = 2 * c31^2 := by
    have h (r : Fin 2) : dot (w r) d = dot (headRow r) (fun _ => 1) := by
      simpa [w] using monomial_signal (headRow r) (fun _ => 1) d p hd
    change energy (fun r => dot (w r) d) = _
    simp_rw [h]
    exact signal_stretch.2
  rw [sig, independent_power, independent_power, col, col]
  constructor
  · field_simp [(hd 0).ne', (hd 1).ne', c31]
    ring
  · unfold energy
    have h₀ := hd 0
    have h₁ := hd 1
    field_simp [c31]
    nlinarith [sq_nonneg ((d 0)^2 - (d 1)^2)]

open CanonicalDecodeDAGAndExactMoE (rnWord rnFold)
open MoEPrefetchAndExactSuperaccumulators (roundBinary32)

/-- Zero-padded K32 dots in two lane orders and two parenthesizations of one
gain-weight product return distinct binary32 words under nearest-even rounding. -/
theorem binary32_reassociation :
    let h : ℚ := 2^24
    let z := List.replicate 29 (0 : ℚ)
    let w : ℚ := 9227469/8388608
    ([h,1,-h] ++ z).Perm ([h,-h,1] ++ z) ∧
    rnWord (rnFold ([h,1,-h] ++ z)) = 0x00000000 ∧
    rnWord (rnFold ([h,-h,1] ++ z)) = 0x3f800000 ∧
    rnWord (w * roundBinary32 (w * 3)) = 0x406851ed ∧
    rnWord (roundBinary32 (w * w) * 3) = 0x406851ec := by
  refine ⟨List.Perm.append (.cons _ (.swap ..)) (.refl _), ?_⟩
  decide +kernel

end
end MLResearch.QFNStartupGainFoldAndMonomialPrecond
