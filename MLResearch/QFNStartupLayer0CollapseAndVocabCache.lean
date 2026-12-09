/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.MI50HyperConnectionFusion

/-! # Track 73 · Startup rank, token dictionaries, causal PLE and serial time

Matrix identities use real arithmetic. Word identities fix the dispatch and its published
representation. Cost ledgers count two FLOPs per multiply-add. The uniform layer and cold
weight models have explicit denominators. -/

namespace MLResearch.QFNStartupLayer0CollapseAndVocabCache

open Finset Matrix
open HCDeltaTrunkAndBranchCoding (trunk trunk_write_rank_one trunk_write_delta)
open MoEPrefetchAndExactSuperaccumulators (roundBinary32 static_cache_exchange isTopK)
open CanonicalDecodeDAGAndExactMoE (rnWord rnFold)
open MI50HyperConnectionFusion (LayerZero PrefixRow)

variable {d r V : ℕ}

/-! ## A. Replication before the first branch norm -/

/-- The startup trunk replicates each embedding coordinate into all four rows. -/
def expand (e : Fin d → ℝ) : trunk d := of fun _ i => e i

/-- A nonzero embedding gives the outer product of the four ones with the embedding,
of matrix rank exactly one. -/
theorem expanded_rank (e : Fin d → ℝ) (he : e ≠ 0) :
    expand e = vecMulVec (1 : Fin 4 → ℝ) e ∧ (expand e).rank = 1 := by
  have h : expand e = vecMulVec (1 : Fin 4 → ℝ) e := by ext; simp [expand, vecMulVec]
  refine ⟨h, ?_⟩
  rw [h]
  simpa only [(trunk_write_delta (0 : trunk d) 1 e).1, add_sub_cancel_left] using
    (trunk_write_rank_one (0 : trunk d) one_ne_zero he)

/-- Every pair has unit cosine and the population variance across branches vanishes.
Each branch uses the embedding's RMS denominator before applying its own gain. -/
theorem startup_geometry (e : Fin d → ℝ) (he : e ≠ 0) (a b : Fin 4) (i : Fin d) :
    let x := expand e a
    let y := expand e b
    (x ⬝ᵥ y) / (Real.sqrt (x ⬝ᵥ x) * Real.sqrt (y ⬝ᵥ y)) = 1 ∧
      (∑ j : Fin 4, (expand e j i - (∑ k : Fin 4, expand e k i) / 4)^2) / 4 = 0 ∧
      ∀ ε : ℝ, x i / Real.sqrt ((x ⬝ᵥ x) / d + ε) = e i / Real.sqrt ((e ⬝ᵥ e) / d + ε) := by
  have hn : 0 ≤ e ⬝ᵥ e := sum_nonneg fun j _ => mul_self_nonneg (e j)
  have hz : e ⬝ᵥ e ≠ 0 := mt dotProduct_self_eq_zero.mp he
  constructor
  · change (e ⬝ᵥ e) / (Real.sqrt (e ⬝ᵥ e) * Real.sqrt (e ⬝ᵥ e)) = 1
    rw [Real.mul_self_sqrt hn, div_self hz]
  · exact ⟨by simp [expand], fun _ => rfl⟩

/-- Entry of the effective matrix, summing four branch blocks after columnwise scaling. -/
noncomputable def effective (W : Fin 4 → Matrix (Fin r) (Fin d) ℝ) (gain : trunk d) :
    Matrix (Fin r) (Fin d) ℝ := of fun o i => ∑ b, W b o i * gain b i

/-- One matrix-vector product implements the original four gain-weighted block reads. -/
theorem collapse_projection (W : Fin 4 → Matrix (Fin r) (Fin d) ℝ) (gain : trunk d)
    (unitRow : Fin d → ℝ) (o : Fin r) :
    (∑ b, (W b *ᵥ (fun i => gain b i * unitRow i)) o) =
      (effective W gain *ᵥ unitRow) o := by
  simp only [mulVec, dotProduct, effective, of_apply, sum_mul, mul_assoc]
  exact sum_comm

/-- Both startup projections use the same normalized embedding, preserving each output
including the quarter-scale used by the following nonlinearities. -/
theorem down_injection_collapse (D : Fin 4 → Matrix (Fin 320) (Fin d) ℝ)
    (J : Fin 4 → Matrix (Fin 4) (Fin d) ℝ) (g : trunk d) (u : Fin d → ℝ) :
    (∀ o, (∑ b, (D b *ᵥ (fun i => g b i * u i)) o) / 4 = (effective D g *ᵥ u) o / 4) ∧
    (∀ o, (∑ b, (J b *ᵥ (fun i => g b i * u i)) o) / 4 = (effective J g *ᵥ u) o / 4) := by
  constructor <;> intro o <;> rw [collapse_projection]

/-- Per-channel pre-gates can vary with token ID. Only the normalized embedding
coordinate is common to the four terms. -/
theorem read_factorization (pre gain : trunk d) (u : Fin d → ℝ) (i : Fin d) :
    (∑ b, pre b i * (gain b i * u i)) = (∑ b, pre b i * gain b i) * u i := by
  simp [sum_mul, mul_assoc]

/-- The two projections together cost four times as many dot FLOPs and FP32 weight
bytes in their branch-major form. HC-up has a separate cost. -/
theorem collapse_ledger :
    let flat := 4 * 2560 * (320 + 4)
    let folded := 2560 * (320 + 4)
    2 * flat = 6635520 ∧ 2 * folded = 1658880 ∧ 4 * flat = 13271040 ∧
      4 * folded = 3317760 ∧ flat = 4 * folded := by decide

/-- Two active channels with unit gains and inputs. Branch rows are (h,1), (-h,0)
and two zero rows. Branch-major accumulation loses the one. Column folding retains it. -/
theorem folded_binary32_witness :
    let h : ℚ := 2^24
    let sequential := rnFold [h, 1, -h, 0, 0, 0, 0, 0]
    let folded := rnFold [rnFold [h, -h, 0, 0], rnFold [1, 0, 0, 0]]
    rnWord sequential = 0x00000000 ∧ rnWord folded = 0x3f800000 ∧
      rnWord sequential ≠ rnWord folded := by decide +kernel

/-! ## B. Exact finite dictionaries at a word-valued cut -/

/-- The actual row-local graph signature through QKV, Z, alpha and beta factors at
equal token IDs across prompts of arbitrary lengths. Extra live words travel with the row. -/
theorem prefix_token_quotient {N P B X : Type*} (s : LayerZero (Fin V) N P B X 10240 6144 48) :
    ∃ F : Fin V → PrefixRow 10240 6144 48 X,
      ∀ (L : ℕ) (ids : Fin L → Fin V) (t : Fin L), s.prefix (s.embed (ids t)) = F (ids t) :=
  MI50HyperConnectionFusion.layer_zero_prefix_factors_through_token s

/-- A table physically indexed only by members of S suffices. At every position,
context and state its hit word XOR the original word is zero; misses execute the kernel. -/
theorem exact_cache_replay {Context State : Type*} {bits : ℕ} (S : Finset (Fin V))
    (F : Fin V → BitVec bits) (kernel : Fin V → ℕ → Context → State → BitVec bits)
    (pureRow : ∀ v t c s, kernel v t c s = F v)
    (table : S → BitVec bits) (filled : ∀ i : S, table i = F i)
    (v : Fin V) (t : ℕ) (c : Context) (s : State) :
    let live := kernel v t c s
    let cached := if h : v ∈ S then table ⟨v, h⟩ else live
    cached = live ∧ cached ^^^ live = 0 := by
  by_cases h : v ∈ S <;> simp [h, filled, pureRow]

/-- Every top-frequency K-set maximizes hit mass among all K-sets, including ties. -/
theorem top_k_hit_optimal (p : Fin V → ℝ) (K : ℕ) (S T : Finset (Fin V))
    (top : isTopK p K S) (budget : T.card = K) : ∑ i ∈ T, p i ≤ ∑ i ∈ S, p i := by
  apply static_cache_exchange p S T (top.1.trans budget.symm)
  intro i hi j hj
  exact top.2 i (mem_sdiff.mp hi).1 j (mem_sdiff.mp hj).2

/-- Payload for K native FP16 mixed rows plus four FP32 gates and the dense HC work
avoided by n hits, with two concrete startup budgets. -/
theorem tier_one_law (K n : ℕ) :
    let entry := 2 * 2560 + 4 * 4
    let flops := 2 * (4 * 2560) * (320 + 320 + 4)
    K * entry = K * 5136 ∧ n * flops = n * 13189120 ∧
      4096 * entry = 21037056 ∧ 16384 * entry = 84148224 := by norm_num

/-- Four GDN vectors and two head-scalar vectors replace the mixed row. Gates retain
their four-byte encoding. FLOPs are relative to the original uncollapsed prefix. -/
theorem tier_two_law (K n : ℕ) :
    let width := 2048 + 2048 + 6144 + 6144 + 48 + 48
    let entry := 2 * width + 4 * 4
    let gdn := 2 * 2560 * width
    width = 16480 ∧ K * entry = K * 32976 ∧ 4096 * entry = 135069696 ∧
      gdn = 84377600 ∧ n * (13189120 + gdn) = n * 97566720 := by norm_num

/-- Replacing a prefix with a table fetch strictly reduces time exactly when the saved
prefix time buys more than one entry at the table's effective bandwidth. -/
theorem lookup_break_even (entry bw saved rest : ℝ) (hb : 0 < bw) :
    (rest + entry / bw < rest + saved ↔ entry / bw < saved) ∧
      (entry / bw < saved ↔ entry < saved * bw) :=
  ⟨add_lt_add_iff_left _, div_lt_iff₀ hb⟩

/-- One cold down/injection FP32 pass plus a two-byte GDN pass gives a conservative
Tier 2 traffic ledger. A full tile of M hits reads M entries. -/
theorem cold_pass_crossover (M : ℕ) :
    let w := 4 * (4 * 2560) * (320 + 4) + 2 * 2560 * 16480
    w = 97648640 ∧ 2500 * 32976 < w ∧
      (M * 32976 < w ↔ M ≤ 2961) ∧ (595 * 32976 < w) := by
  dsimp only
  exact ⟨by decide, by decide, by omega, by decide⟩

/-! ## C. Current row and causal history in layer-one PLE -/

/-- A scalar channel of a four-tap depthwise kernel. The window is oldest first;
its producer chooses the dilation. -/
noncomputable def fourTap (c x : Fin 4 → ℝ) : ℝ := ∑ j, c j * x j

/-- Tap three multiplies the current row. Over arbitrary histories, a function of the
current row can reproduce all convolution outputs exactly iff all earlier taps vanish. -/
theorem causal_split (c x : Fin 4 → ℝ) :
    fourTap c x = c 3 * x 3 + (∑ j : Fin 3, c j.castSucc * x j.castSucc) ∧
      ((∃ F : ℝ → ℝ, ∀ w, fourTap c w = F (w 3)) ↔ ∀ j : Fin 3, c j.castSucc = 0) := by
  have splitAt (w : Fin 4 → ℝ) :
      fourTap c w = c 3 * w 3 + ∑ j : Fin 3, c j.castSucc * w j.castSucc := by
    rw [fourTap, Fin.sum_univ_castSucc, add_comm]
    rfl
  refine ⟨splitAt x, ?_, ?_⟩
  · rintro ⟨F, eqn⟩ j
    have hz : 0 = F 0 := by simpa [fourTap] using eqn 0
    have hn : (3 : Fin 4) ≠ j.castSucc := j.castSucc_ne_last.symm
    simpa [fourTap, mul_ite, hn, ← hz] using eqn (fun k => if k = j.castSucc then 1 else 0)
  · exact fun h => ⟨fun z => c 3 * z, fun w => by simp [splitAt, h]⟩

/-- For a nonzero tap, its contribution factors through the token precisely when the
input channel does. The forward recovery divides by the tap. -/
theorem current_tap_fold_iff {I Token : Type*} (id : I → Token) (x : I → ℝ)
    (c : ℝ) (hc : c ≠ 0) :
    (∃ prep : Token → ℝ, ∀ t, c * x t = prep (id t)) ↔
      ∃ row : Token → ℝ, ∀ t, x t = row (id t) := by
  constructor
  · rintro ⟨prep, h⟩
    exact ⟨fun v => prep v / c, fun t => (eq_div_iff hc).2 (by rw [mul_comm, h])⟩
  · rintro ⟨row, h⟩
    exact ⟨fun v => c * row v, fun t => by rw [h]⟩

/-- A tap's sum of squared weights is channel count times squared RMS. That common
factor cancels in its share of total depthwise kernel energy. -/
theorem current_energy_fraction (channels : ℝ) (hc : channels ≠ 0)
    (energy rms : Fin 4 → ℝ) (squares : ∀ j, energy j = channels * rms j ^ 2) :
    energy 3 / (∑ j, energy j) =
      rms 3 ^ 2 / (rms 0 ^ 2 + rms 1 ^ 2 + rms 2 ^ 2 + rms 3 ^ 2) := by
  simp only [squares, ← mul_sum, mul_div_mul_left _ _ hc]
  congr 1
  simp [Fin.sum_univ_succ, add_assoc]

/-- The exact rational from the four printed RMS values exceeds 97.9 percent. -/
theorem profiled_tap_energy :
    let f : ℚ := 3814^2 / (277^2 + 294^2 + 368^2 + 3814^2)
    f = 14546596/14845185 ∧ 979/1000 < f ∧ 1-f = 298589/14845185 := by norm_num

/-- Exact truncation residual and its sharp squared Cauchy–Schwarz bound per channel.
A history proportional to the three historical weights attains the bound. -/
theorem truncation_error (c x : Fin 4 → ℝ) :
    let tail := fun j : Fin 3 => c j.castSucc
    let past := fun j : Fin 3 => x j.castSucc
    fourTap c x - c 3 * x 3 = ∑ j, tail j * past j ∧
      (fourTap c x - c 3 * x 3)^2 ≤ (∑ j, tail j ^ 2) * ∑ j, past j ^ 2 := by
  dsimp only
  rw [(causal_split c x).1, add_sub_cancel_left]
  exact ⟨rfl, sum_mul_sq_le_sq_mul_sq ..⟩

/-- Scalar fixture with the published RMS magnitudes rounded to binary32 as taps.
For current input one, switching just the oldest history input from zero to one
changes the output word. Truncation returns the first word on both histories. -/
theorem history_word_obstruction :
    let c₀ := roundBinary32 (277/100000)
    let c₃ := roundBinary32 (3814/100000)
    rnWord (0 * c₀ + c₃) = 0x3d1c38b0 ∧ rnWord (1 * c₀ + c₃) = 0x3d27913e ∧
      rnWord c₃ ≠ rnWord (1 * c₀ + c₃) := by decide +kernel

/-- Two reachable layer-one states at the same token with distinct gates on a live
value rule out a token-only replacement for that gated value. -/
theorem gate_state_obstruction {Token State : Type*} (v : Token) (g : State → ℝ)
    (a b : State) (hg : g a ≠ g b) (value : ℝ) (hv : value ≠ 0) :
    ¬ ∃ store : Token → ℝ, store v = g a * value ∧ store v = g b * value := by
  rintro ⟨_, ha, hb⟩
  exact hg (mul_right_cancel₀ hv (ha.symm.trans hb))

/-! ## D. Milliseconds and Amdahl bounds -/

/-- Ideal speedup with eligible baseline fraction f and zero-cost hit fraction H. -/
noncomputable def speed (f H : ℝ) : ℝ := 1 / (1 - f * H)

/-- Subtracting the hit-weighted eligible milliseconds from the baseline gives the
normalized Amdahl formula. -/
theorem amdahl_time_ratio (T f H : ℝ) (hT : T ≠ 0) :
    T / (T - T * f * H) = speed f H := by
  rw [show T - T * f * H = T * (1 - f * H) by ring, speed]
  simpa using mul_div_mul_left (1 : ℝ) (1 - f * H) hT

/-- Full hit coverage is the upper bound at fixed eligible fraction below one. -/
theorem full_hit_ceiling {f H : ℝ} (hf : 0 ≤ f) (small : f < 1) (hit : H ≤ 1) :
    speed f H ≤ 1 / (1 - f) := by
  apply one_div_le_one_div_of_le (sub_pos.mpr small)
  have := mul_le_mul_of_nonneg_left hit hf
  linarith

/-- With at most one of 48 uniform layers eligible, 48/47 is sharp. -/
theorem uniform_layer_ceiling {f H : ℝ} (hf : 0 ≤ f) (scope : f ≤ 1/48) (hit : H ≤ 1) :
    speed f H ≤ 48/47 ∧ speed (1/48) 1 = 48/47 := by
  refine ⟨(full_hit_ceiling hf (by linarith) hit).trans ?_, by norm_num [speed]⟩
  apply (div_le_iff₀ (show 0 < 1-f by linarith)).2
  linarith

/-- Under equal layer times the recurrence and MoE consume part of the first layer;
head and peer transfers add serial work outside all layers. -/
theorem charged_prefix_budget (pre gdn moe head peer : ℝ)
    (cost : 0 < gdn + moe) (total : 0 < 48 * (pre + gdn + moe) + head + peer) :
    let T := 48 * (pre + gdn + moe) + head + peer
    pre / T < (1 - (head + peer) / T) / 48 := by
  dsimp only
  field_simp
  nlinarith

/-- Charging the audit's head and peer milliseconds before dividing the remaining
24.22 ms transaction among 48 uniform layers gives a ceiling below 1.015. -/
theorem charged_f15_ceiling {f H : ℝ} (hf : 0 ≤ f) (hit : H ≤ 1)
    (scope : f ≤ (1 - (4.647 + 4.331)/24.22)/48) :
    speed f H ≤ 1 / (1 - (1 - (4.647 + 4.331)/24.22)/48) ∧ speed f H < 1.015 := by
  have hs : f < 1 := by linarith
  have bound := (full_hit_ceiling hf hs hit).trans
    (one_div_le_one_div_of_le (by norm_num : (0:ℝ) < 1 - (1 - (4.647 + 4.331)/24.22)/48)
      (sub_le_sub_left scope 1))
  exact ⟨bound, lt_of_le_of_lt bound (by norm_num)⟩

/-- A half-price head at nine times Layer 0 saves at least 4.5 times the milliseconds.
Strict improvement over 4.5 is equivalent to a strict share inequality. -/
theorem priority_dominance {T f head : ℝ} (hT : 0 < T) (larger : 9 * f ≤ head) :
    (9/2) * (T*f) ≤ T*head/2 ∧ ((9/2) * (T*f) < T*head/2 ↔ 9*f < head) := by
  constructor
  · nlinarith [mul_nonneg (sub_nonneg.mpr larger) hT.le]
  · constructor
    · intro h
      by_contra! neg
      nlinarith [mul_nonneg (sub_nonneg.mpr neg) hT.le]
    · intro h
      nlinarith [mul_pos (sub_pos.mpr h) hT]

/-- Both the rounded 19.2 percent comparison and the original measured milliseconds
give strict dominance at the largest uniform Layer-0 budget. -/
theorem head_priority_f15 :
    (0.192 / 2 / (1/48) : ℚ) = 4.608 ∧
      (4.647/2 : ℚ) = 2.3235 ∧ (4.647/2 : ℚ) > (9/2) * (24.22/48) := by norm_num

end MLResearch.QFNStartupLayer0CollapseAndVocabCache
