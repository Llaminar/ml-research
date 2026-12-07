/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.ProjectionAlgebraAndGauges
import MLResearch.ProjectionGateAndRecurrenceCerts
import MLResearch.MTPTileAndThroughput

/-!
# HyperConnection residual certificates and terminal prefill

The four-branch mixer uses real sigmoid and fixed normalized branch values. The K32
radius uses the decoded second activation bank of TwoTermQ8. Rounding certificates
apply to monotone rounding of enclosed values.

For ordinary last-logit prefill, layer 47 publishes a causal cache and runs a row-local
suffix. Its observable outputs are the entire cache and the last logit vector. The
TP1 ledgers for Llaminar revision `b175b9e5` charge two operations per dense MAC.
-/

namespace MLResearch.HyperConnectionAndTerminalPrefill

open Finset
open GDNContractiveQuantAndDecay (sigmoid sigmoid_mem_unit)
open ProjectionGateAndRecurrenceCerts (sigmoid_strict_mono)
open QSAExactQuantizedRoundingSkip (amax)
open MTPTileAndThroughput (passes)

noncomputable section

/-- One output coordinate of the four-branch HC read, with fixed normalized branches. -/
def hcMix (n z : Fin 4 → ℝ) : ℝ := (1 / 4 : ℝ) * ∑ b, sigmoid (z b) * n b

/-- The logistic derivative, expressed in terms of the gate value. -/
def sigmoidDeriv (z : ℝ) : ℝ := sigmoid z * (1 - sigmoid z)

private theorem sigmoid_zero : sigmoid 0 = 1 / 2 := by norm_num [sigmoid]

private theorem sigmoid_neg (z : ℝ) : sigmoid (-z) = 1 - sigmoid z := by
  rw [sigmoid, sigmoid, neg_neg, Real.exp_neg]
  have h := Real.exp_pos z
  field_simp
  ring

private theorem sigmoid_deriv_nonneg (z : ℝ) : 0 ≤ sigmoidDeriv z :=
  mul_nonneg (sigmoid_mem_unit z).1.le (sub_nonneg.mpr (sigmoid_mem_unit z).2.le)

private theorem sigmoid_quarter (x y : ℝ) :
    |sigmoid x - sigmoid y| ≤ (1 / 4) * |x - y| := by
  simpa only [sigmoid, one_div, QSAExactQuantizedRoundingSkip.sigmoid] using
    QSAExactQuantizedRoundingSkip.sigmoid_lipschitz_quarter x y

/-- The logistic derivative is symmetric about zero. -/
theorem sigmoid_deriv_even (z : ℝ) : sigmoidDeriv (-z) = sigmoidDeriv z := by
  rw [sigmoidDeriv, sigmoidDeriv, sigmoid_neg]
  ring

/-- On the nonnegative half-line moving farther from zero strictly decreases the derivative. -/
theorem sigmoid_deriv_strict_anti_on : StrictAntiOn sigmoidDeriv (Set.Ici 0) := by
  intro x hx y _ hxy
  have hx' : 1 / 2 ≤ sigmoid x := sigmoid_zero ▸ sigmoid_strict_mono.monotone hx
  have hxy' := sigmoid_strict_mono hxy
  unfold sigmoidDeriv
  nlinarith only [mul_pos (sub_pos.mpr hxy') (show 0 < sigmoid y + sigmoid x - 1 by linarith)]

private theorem sigmoid_deriv_abs (z : ℝ) : sigmoidDeriv |z| = sigmoidDeriv z := by
  rcases le_total 0 z with h | h
  · rw [abs_of_nonneg h]
  · rw [abs_of_nonpos h, sigmoid_deriv_even]

/-- Every point in the interval has slope at most the slope at its minimum absolute radius. -/
theorem sigmoid_deriv_le_interval_peak {z z₀ ρ : ℝ} (hz : z ∈ Set.Icc (z₀ - ρ) (z₀ + ρ)) :
    sigmoidDeriv z ≤ sigmoidDeriv (max 0 (|z₀| - ρ)) := by
  obtain ⟨hl, hu⟩ := hz
  have hd : |z₀ - z| ≤ ρ := abs_le.mpr ⟨by linarith, by linarith⟩
  have h := (abs_sub_abs_le_abs_sub z₀ z).trans hd
  rw [← sigmoid_deriv_abs z]
  exact sigmoid_deriv_strict_anti_on.antitoneOn (le_max_left 0 (|z₀| - ρ)) (abs_nonneg z)
    (max_le (abs_nonneg _) (by linarith))

/-- The interval actually attains the announced peak, including for a singleton or a
negative interval whose closest endpoint is the negative of the radius. -/
theorem sigmoid_deriv_interval_maximum (z₀ : ℝ) {ρ : ℝ} (hρ : 0 ≤ ρ) :
    IsGreatest (sigmoidDeriv '' Set.Icc (z₀ - ρ) (z₀ + ρ)) (sigmoidDeriv (max 0 (|z₀| - ρ))) := by
  refine ⟨?_, fun _ ⟨_, hz, he⟩ => he ▸ sigmoid_deriv_le_interval_peak hz⟩
  by_cases h : |z₀| ≤ ρ
  · rw [max_eq_left (sub_nonpos.mpr h)]
    obtain ⟨hl, hu⟩ := abs_le.mp h
    exact ⟨0, ⟨by linarith, by linarith⟩, rfl⟩
  · rw [max_eq_right (by linarith : 0 ≤ |z₀| - ρ)]
    rcases le_total 0 z₀ with hz | hz
    · rw [abs_of_nonneg hz]
      exact ⟨_, ⟨le_rfl, by linarith⟩, rfl⟩
    · rw [abs_of_nonpos hz, show -z₀ - ρ = -(z₀ + ρ) by ring]
      exact ⟨_, ⟨by linarith, le_rfl⟩, (sigmoid_deriv_even _).symm⟩

private theorem hc_mix_error (n z z₀ e : Fin 4 → ℝ)
    (he : ∀ b, |sigmoid (z b) - sigmoid (z₀ b)| ≤ e b) :
    |hcMix n z - hcMix n z₀| ≤ (1 / 4) * ∑ b, |n b| * e b := by
  rw [hcMix, hcMix, ← mul_sub, ← sum_sub_distrib, abs_mul,
    abs_of_nonneg (by norm_num : 0 ≤ (1 / 4 : ℝ))]
  apply mul_le_mul_of_nonneg_left _ (by norm_num)
  refine (abs_sum_le_sum_abs ..).trans (sum_le_sum fun b _ => ?_)
  rw [← sub_mul, abs_mul, mul_comm]
  exact mul_le_mul_of_nonneg_left (he b) (abs_nonneg _)

/-- Global HC sensitivity for arbitrary signed normalized branches. -/
theorem hc_mix_global_sensitivity (n z z₀ : Fin 4 → ℝ) :
    |hcMix n z - hcMix n z₀| ≤ (1 / 16) * ∑ b, |n b| * |z b - z₀ b| := by
  calc
    _ ≤ (1 / 4) * ∑ b, |n b| * ((1 / 4) * |z b - z₀ b|) :=
      hc_mix_error n z z₀ _ fun b => sigmoid_quarter _ _
    _ = _ := by simp_rw [mul_left_comm (|n _|) (1 / 4), ← mul_sum, ← mul_assoc]; norm_num

/-- No smaller global coefficient works, even when all four branches and logits coincide. -/
theorem hc_mix_global_constant_optimal {C : ℝ}
    (bound : ∀ n z z₀ : Fin 4 → ℝ, |hcMix n z - hcMix n z₀| ≤ C * ∑ b, |n b| * |z b - z₀ b|) :
    1 / 16 ≤ C := by
  have test (x : ℝ) : |sigmoid x - 1 / 2| ≤ C * (4 * |x|) := by
    simpa [hcMix, sigmoid_zero] using bound (fun _ => 1) (fun _ => x) (fun _ => 0)
  have hC : 0 ≤ C := by
    have h := (abs_nonneg _).trans (test 1)
    norm_num at h
    linarith
  by_contra! hsmall
  let h := 1 - 16 * C
  have hh : 0 < h := by dsimp [h]; linarith
  have hp : 0 < 1 + h := by linarith
  have hlog := Real.log_le_sub_one_of_pos hp
  have hgate : sigmoid (Real.log (1 + h)) = (1 + h) / (2 + h) := by
    rw [sigmoid, Real.exp_neg, Real.exp_log hp]
    field_simp
    ring
  have ht := (le_abs_self _).trans (test (Real.log (1 + h)))
  rw [hgate, abs_of_nonneg (Real.log_nonneg (by linarith))] at ht
  have hub : (1 + h) / (2 + h) - 1 / 2 ≤ C * (4 * h) :=
    ht.trans (mul_le_mul_of_nonneg_left (by linarith) hC)
  have he := (div_le_iff₀ (show 0 < 2 + h by linarith)).mp (sub_le_iff_le_add.mp hub)
  have hn : 8 * C * (2 + h) < 1 := by dsimp [h]; nlinarith [sq_nonneg C]
  nlinarith only [he, mul_pos hh (sub_pos.mpr hn)]

/-- A secant starting at a nonnegative logit is bounded by the tangent slope there.
Writing the exponential ratio explicitly also handles coincident endpoints. -/
private theorem sigmoid_positive_secant {a b : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) :
    sigmoid b - sigmoid a ≤ sigmoidDeriv a * (b - a) := by
  let u := Real.exp (-a)
  let v := Real.exp (-(b - a))
  have hu : 0 < u := Real.exp_pos _
  have hv : 0 < v := Real.exp_pos _
  have hu₁ : u ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
  have hv₁ : v ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
  have hb : Real.exp (-b) = u * v := by
    dsimp [u, v]
    rw [← Real.exp_add]
    congr 1
    ring
  have hdiff : sigmoid b - sigmoid a = sigmoidDeriv a * ((1 - v) * ((1 + u) / (1 + u * v))) := by
    unfold sigmoidDeriv sigmoid
    rw [hb]
    change 1 / (1 + u * v) - 1 / (1 + u) = (1 / (1 + u) * (1 - 1 / (1 + u))) * _
    field_simp
    ring
  have hratio : (1 + u) / (1 + u * v) ≤ 2 / (1 + v) := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith only [mul_nonneg (sub_nonneg.mpr hu₁) (sub_nonneg.mpr hv₁)]
  have hstep := (le_abs_self _).trans (sigmoid_quarter (b - a) 0)
  rw [sigmoid_zero, sub_zero, abs_of_nonneg (sub_nonneg.mpr hab)] at hstep
  change 1 / (1 + v) - 1 / 2 ≤ _ at hstep
  have hfrac : (1 - v) * (2 / (1 + v)) = 4 * (1 / (1 + v) - 1 / 2) := by
    field_simp
    ring
  rw [hdiff]
  apply mul_le_mul_of_nonneg_left _ (sigmoid_deriv_nonneg a)
  exact (mul_le_mul_of_nonneg_left hratio (sub_nonneg.mpr hv₁)).trans (by rw [hfrac]; linarith)

private theorem sigmoid_tail_bound {t x y : ℝ} (ht : 0 ≤ t) (hx : t ≤ x) (hy : t ≤ y) :
    |sigmoid x - sigmoid y| ≤ sigmoidDeriv t * |x - y| := by
  have ordered {a b : ℝ} (ha : t ≤ a) (hab : a ≤ b) :
      |sigmoid b - sigmoid a| ≤ sigmoidDeriv t * |b - a| := by
    rw [abs_of_nonneg (sub_nonneg.mpr (sigmoid_strict_mono.monotone hab)),
      abs_of_nonneg (sub_nonneg.mpr hab)]
    exact (sigmoid_positive_secant (ht.trans ha) hab).trans
      (mul_le_mul_of_nonneg_right (sigmoid_deriv_strict_anti_on.antitoneOn ht (ht.trans ha) ha)
        (sub_nonneg.mpr hab))
  rcases le_total y x with h | h
  · exact ordered hy h
  · rw [abs_sub_comm, abs_sub_comm x]
    exact ordered hx h

/-- The distance-sensitive secant bound uses the interval's exact peak slope. -/
theorem sigmoid_local_sensitivity {z z₀ ρ : ℝ} (hz : |z - z₀| ≤ ρ) :
    |sigmoid z - sigmoid z₀| ≤ sigmoidDeriv (max 0 (|z₀| - ρ)) * |z - z₀| := by
  have hρ := (abs_nonneg _).trans hz
  obtain ⟨hl, hu⟩ := abs_le.mp hz
  by_cases h : |z₀| ≤ ρ
  · rw [max_eq_left (sub_nonpos.mpr h)]
    convert sigmoid_quarter z z₀ using 1
    norm_num [sigmoidDeriv, sigmoid_zero]
  · have ht : 0 ≤ |z₀| - ρ := by linarith
    rw [max_eq_right ht]
    rcases le_total 0 z₀ with h₀ | h₀
    · rw [abs_of_nonneg h₀] at ht ⊢
      exact sigmoid_tail_bound ht (by linarith) (by linarith)
    · rw [abs_of_nonpos h₀] at ht ⊢
      have hn := sigmoid_tail_bound (x := -z) (y := -z₀) ht (by linarith) (by linarith)
      simpa only [sigmoid_neg, sub_sub_sub_cancel_left, neg_sub_neg, abs_sub_comm z₀ z,
        abs_sub_comm (sigmoid z₀) (sigmoid z)] using hn

/-- Each branch pays its own local saturation slope and certified logit radius. -/
theorem hc_mix_local_sensitivity (n z z₀ ρ : Fin 4 → ℝ) (hz : ∀ b, |z b - z₀ b| ≤ ρ b) :
    |hcMix n z - hcMix n z₀| ≤
      (1 / 4) * ∑ b, |n b| * sigmoidDeriv (max 0 (|z₀ b| - ρ b)) * ρ b := by
  simp_rw [mul_assoc (|n _|)]
  apply hc_mix_error
  intro b
  exact (sigmoid_local_sensitivity (hz b)).trans
    (mul_le_mul_of_nonneg_left (hz b) (sigmoid_deriv_nonneg _))

/-- An omitted subset of one K32 block may use any envelope for its decoded residual. -/
theorem k32_omitted_dot_bound (omitted : Finset (Fin 32)) (u r : Fin 32 → ℝ) {rMax : ℝ}
    (hr : ∀ k ∈ omitted, |r k| ≤ rMax) :
    |∑ k ∈ omitted, u k * r k| ≤ ∑ k ∈ omitted, |u k| * rMax := by
  refine (abs_sum_le_sum_abs ..).trans (sum_le_sum fun k hk => ?_)
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (hr k hk) (abs_nonneg _)

/-- The grouped radius uses the weight L1 sum and the actual residual L∞ maximum in each
omitted K32 block. Empty omission sets contribute zero. -/
theorem grouped_k32_residual_radius {B : Type*} (omitted : Finset B) (u r : B → Fin 32 → ℝ) :
    |∑ b ∈ omitted, ∑ k, u b k * r b k| ≤
      ∑ b ∈ omitted, (∑ k, |u b k|) * amax (by decide) (r b) := by
  refine (abs_sum_le_sum_abs ..).trans (sum_le_sum fun b _ => ?_)
  rw [sum_mul]
  exact k32_omitted_dot_bound univ (u b) (r b) fun k hk => le_sup' (fun j => |r b j|) hk

private theorem sigmoid_fp32_midpoint :
    sigmoid (Real.log ((2 ^ 25 : ℝ) - 1)) = 1 - 1 / (2 ^ 25 : ℝ) := by
  rw [sigmoid, Real.exp_neg, Real.exp_log (by norm_num)]
  norm_num

/-- Exact entrance into the binary32 unit rounding cell, including the tie to even. -/
theorem sigmoid_fp32_unit_iff (z : ℝ) :
    1 - 1 / (2 ^ 25 : ℝ) ≤ sigmoid z ↔ Real.log ((2 ^ 25 : ℝ) - 1) ≤ z := by
  rw [← sigmoid_fp32_midpoint, sigmoid_strict_mono.le_iff_le]

/-- The integer lower-logit screen at 18 clears the binary32 midpoint strictly. -/
theorem sigmoid_fp32_unit_of_eighteen {z : ℝ} (hz : 18 ≤ z) :
    1 - 1 / (2 ^ 25 : ℝ) < sigmoid z := by
  have h₃ : 18 ≤ Real.exp 3 := (show (18 : ℝ) ≤ ∑ i ∈ range 6, (3 : ℝ) ^ i / i.factorial by
    norm_num [sum_range_succ, Nat.factorial_succ]).trans (Real.sum_le_exp_of_nonneg (by norm_num) 6)
  have he : (2 ^ 25 : ℝ) - 1 < Real.exp 18 := calc
    _ < (18 : ℝ) ^ 6 := by norm_num
    _ ≤ Real.exp 3 ^ 6 := pow_le_pow_left₀ (by norm_num) h₃ _
    _ = Real.exp 18 := by norm_num [← Real.exp_nat_mul]
  rw [← sigmoid_fp32_midpoint]
  exact sigmoid_strict_mono (((Real.log_lt_iff_lt_exp (by norm_num)).mpr he).trans_le hz)

/-- Equal rounded endpoints certify every intermediate value, also at cell boundaries. -/
theorem rounding_cell_endpoints {α β : Type*} [Preorder α] [PartialOrder β]
    {round : α → β} (hm : Monotone round) {lo x hi : α} (hx : x ∈ Set.Icc lo hi)
    (he : round lo = round hi) : round x = round lo :=
  le_antisymm ((hm hx.2).trans he.ge) (hm hx.1)

/-- One residual K32 dot, all ten blocks in all 97 mixers, and the final additions
when the entire second bank can be omitted. -/
theorem two_term_residual_dot_ledger :
    2 * 32 * 10240 = 655360 ∧ 97 * 10 * 655360 = 635699200 ∧ 97 * 10240 = 993280 := by decide

/-- A coordinate zero in both decoded banks contributes zero and costs two MACs per output. -/
theorem double_zero_column_ledger (w : Fin 10240 → ℝ) {p r : ℝ} (hp : p = 0) (hr : r = 0) :
    (∀ j, w j * p + w j * r = 0) ∧ 2 * 2 * 10240 = 40960 := by simp [hp, hr]

/-! ## Layer 47 and the last-logit observation -/

/-- Row-local operations after the cache-producing fork. The query can include the index
query. Attention consumes its visible cache prefix, and each stage can capture row parameters. -/
structure postCacheStages (X Q Prefix Channel A F M T Logits : Type*) where
  /-- Form the attention query and any index query from the input row. -/
  query : X → Q
  /-- Read the visible cache prefix using this row's query. -/
  attend : Q → Prefix → Channel → ℝ
  /-- Compute the channel gates applied to the attention read. -/
  gate : X → Channel → ℝ
  /-- Project the gated attention channels back to the block output. -/
  output : (Channel → ℝ) → A
  /-- Inject the attention output into the row's HC branches. -/
  attnInject : X → A → X
  /-- Read the post-attention branches for the FFN. -/
  ffnHc : X → F
  /-- Evaluate routing and the routed and shared expert outputs. -/
  moeFfn : F → M
  /-- Inject the combined expert output into the post-attention branches. -/
  ffnInject : X → M → X
  /-- Read the final branches to produce the head input. -/
  terminalHc : X → T
  /-- Project the head input to the vocabulary logits. -/
  lmHead : T → Logits

variable {N : ℕ} {X K V IndexKey Q Channel A F M T Logits : Type*}

/-- The cache publisher can inspect the input prefix through its own row, including for
pooled index keys. QSA sees the published prefix. All subsequent stages consume local
values. The pair exposes the reusable cache and the per-row logits of the full run. -/
def layer47Prefill (input : Fin N → X)
    (publish : (i : Fin N) → (Fin (i.val + 1) → X) → K × V × IndexKey)
    (stages : (i : Fin N) →
      postCacheStages X Q (Fin (i.val + 1) → K × V × IndexKey) Channel A F M T Logits) :
    (Fin N → K × V × IndexKey) × (Fin N → Logits) :=
  let cache := fun i => publish i (fun j => input ⟨j.val, by omega⟩)
  let attention := ProjectionAlgebraAndGauges.causalQsaRows (fun i => (stages i).attend) cache
    (fun i => (stages i).query (input i)) (fun i => (stages i).gate (input i))
    (fun i => (stages i).output)
  (cache, fun i =>
    let s := stages i
    let postAttn := s.attnInject (input i) (attention i)
    let postFfn := s.ffnInject postAttn (s.moeFfn (s.ffnHc postAttn))
    s.lmHead (s.terminalHc postFfn))

/-- With `n + 1` input rows, two schedules may replace every post-cache stage on the first
`n` rows arbitrarily. Agreement of the retained stages at row `n` gives identical final
logits and identical main key, value, and index key entries at every position. -/
theorem layer47_last_logit_noninterference {n : ℕ} (input : Fin (n + 1) → X)
    (publish : (i : Fin (n + 1)) → (Fin (i.val + 1) → X) → K × V × IndexKey)
    (full pruned : (i : Fin (n + 1)) →
      postCacheStages X Q (Fin (i.val + 1) → K × V × IndexKey) Channel A F M T Logits)
    (hlast : pruned (Fin.last n) = full (Fin.last n)) :
    let baseline := layer47Prefill input publish full
    let result := layer47Prefill input publish pruned
    result.2 (Fin.last n) = baseline.2 (Fin.last n) ∧ ∀ i, result.1 i = baseline.1 i := by
  dsimp only
  exact ⟨by simp only [layer47Prefill, ProjectionAlgebraAndGauges.causalQsaRows, hlast],
    fun _ => rfl⟩

/-- Llaminar's ordinary last-logit path still runs MoE, FFN HC and terminal HC on each
discarded row. Each of the two HC reads can also charge its 10,240 final additions. -/
theorem llaminar_dead_suffix_ledger :
    2 * 2560 * 512 + 11 * (3 * 2 * 2560 * 640) + 2 * 2560 = 110760960 ∧
    3 * (2 * 320 * 10240) = 19660800 ∧ 19660800 + 2 * 4 * 10240 = 19742720 ∧
    110760960 + 19742720 + 19660800 = 150164480 ∧
    150164480 + 2 * 10240 = 150184960 := by decide

/-- Full QFN savings per discarded row. The last two extensions charge attention injection
and index Q, then a vocabulary projection for a baseline that evaluates every head row. -/
theorem layer47_dead_work_ledger :
    3 * (2 * 6144 * 2560) = 94371840 ∧ 150164480 + 94371840 = 244536320 ∧
    150184960 + 94371840 = 244556800 ∧ 2 * 4 * 10240 = 81920 ∧
    2 * 512 * 2560 = 2621440 ∧ 244556800 + 81920 + 2621440 = 247260160 ∧
    2 * 248320 * 2560 = 1271398400 ∧ 247260160 + 1271398400 = 1518658560 := by decide

/-! ## Layer-1 PLE and prefill accounting -/

/-- Concatenate the 16 gathered 160-wide rows in head order. The tuple contains the
actual table indices after n-gram hashing, chunk history, and EOS handling. -/
def pleEmbedding {Word : Type*} (table : Fin 16 → ℕ → Fin 160 → Word)
    (ids : Fin 16 → ℕ) (j : Fin 2560) : Word :=
  let p : Fin 16 × Fin 160 := finProdFinEquiv.symm j
  table p.1 (ids p.1) p.2

/-- Equality of the gathered tuple at two positions suffices to reuse their full embedding
and both projected vectors under any fixed deterministic key and value implementations. -/
theorem ple_tuple_deduplication {Pos Word : Type*} (table : Fin 16 → ℕ → Fin 160 → Word)
    (ids : Pos → Fin 16 → ℕ)
    (key : (Fin 2560 → Word) → Fin 10240 → Word) (value : (Fin 2560 → Word) → Fin 2560 → Word)
    {i j : Pos} (he : ids i = ids j) :
    let emb := fun p => pleEmbedding table (ids p)
    emb i = emb j ∧ key (emb i) = key (emb j) ∧ value (emb i) = value (emb j) := by
  dsimp only
  rw [he]
  exact ⟨rfl, rfl, rfl⟩

/-- Compute once per distinct ordered tuple. The image cardinality gives the actual number
of distinct tuples, including zero for the empty batch. -/
theorem ple_distinct_tuple_savings {B : ℕ} (ids : Fin B → Fin 16 → ℕ) :
    let U := (univ.image ids).card
    U ≤ B ∧ 2 * 10240 * 2560 = 52428800 ∧ 2 * 2560 * 2560 = 13107200 ∧
      (52428800 * B + 13107200 * B) - (52428800 * U + 13107200 * U) = 65536000 * (B - U) := by
  intro U
  have hU : U ≤ B := (card_image_le).trans_eq (by simp)
  exact ⟨hU, rfl, rfl, by omega⟩

/-- Ordinary PLE runs both projections on every row up to the captured capacity. -/
theorem ple_padding_overcompute {C N : ℕ} (h : N ≤ C) :
    52428800 * C + 13107200 * C = (52428800 * N + 13107200 * N) + 65536000 * (C - N) := by omega

/-- Two unused routed FP32 arrays in fused GFX9 HCFFN, in bytes of scratch reservation. -/
theorem gfx9_fused_scratch_bytes (C : ℕ) :
    2 * (C * 10 * 640) * 4 = 51200 * C ∧ 51200 * 512 = 26214400 := by omega

/-- TP1 phase 4c emits width-16 tiles. Unused indices run from the live count to the
issued extent. The eight occupancies are listed in the same order as their populations. -/
theorem tm16_padding_occupancy (c : ℕ) :
    let unused := fun n => (Finset.Ico n (16 * passes n 16)).card
    unused c = 16 * passes c 16 - c ∧ unused c < 16 ∧
      [1, 2, 4, 8, 10, 12, 16, 17].map unused = [15, 14, 12, 8, 6, 4, 0, 15] := by
  refine ⟨Nat.card_Ico .., ?_, by decide⟩
  simp only [Nat.card_Ico, passes]
  omega

/-- LMHeadStage's FP32 estimator and the Q8_0 payload for the same vocabulary matrix.
A packed K32 block occupies 34 bytes. -/
theorem lm_head_weight_overcount :
    248320 * 2560 * 4 = 2542796800 ∧ 248320 * (2560 / 32) * 34 = 675430400 ∧
    2542796800 - 675430400 = 1867366400 := by decide

end

end MLResearch.HyperConnectionAndTerminalPrefill
