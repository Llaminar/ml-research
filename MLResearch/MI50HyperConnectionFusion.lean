/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

import MLResearch.CanonicalDecodeDAGAndExactMoE
import MLResearch.HCDeltaTrunkAndBranchCoding
import MLResearch.HyperConnectionAndTerminalPrefill
import MLResearch.MLAGaugeMicroscalingAndExactPath
import Mathlib.Algebra.Order.Floor.Div
import Mathlib.Analysis.Complex.ExponentialBounds

/-!
# MI50 HyperConnection fusion and Layer-0 deduplication

Word equality is relative to a fixed dispatched program. A cut identifies leaves of its
ordered reduction with actual subtrees. A K32 packet includes its FP32 scale even if all
codes vanish. Layer-0 scatter restores every live row before the first causal convolution.
Traffic is logical payload per participant. Time ratios refer to the stated serial model.

The concrete finite rounding witnesses use nearest-even arithmetic. Kernel operations in
the schedule theorems are parameters, so the same proofs apply separately to the standalone,
retained GDN/HC-FFN, and retained QSA arithmetic.
-/

namespace MLResearch.MI50HyperConnectionFusion

open Finset
open HCDeltaTrunkAndBranchCoding (trunk trunkWrite trunk_write_delta trunk_write_rank_one)
open GDNContractiveQuantAndDecay (sigmoid sigmoid_mem_unit)
open MoEPrefetchAndExactSuperaccumulators (nearestEven roundBinary32)
open MLAGaugeMicroscalingAndExactPath (roundFiniteBinary)
open scoped InnerProductSpace

/-- Observable binary32 payload, including either sign of zero. -/
abbrev Word := BitVec 32
/-- Branch-major layout. The flat address of (b,h) is 2560 b + h. -/
abbrev TrunkRow := Fin 4 × Fin 2560 → Word
/-- One complete K32 block in lane order. -/
abbrev Block := Fin 32 → Word
/-- Separate FP32 scale and the 32 bytes in their storage order. -/
abbrev Packet := Word × (Fin 32 → BitVec 8)

/-- Ordered source expression. Repeated leaf indices share a valuation. -/
inductive NormTree (ι : Type*) where
  | leaf (i : ι)
  | literal (w : Word)
  | add (left right : NormTree ι)
  | fma (x y acc : NormTree ι)

/-- Three K32 policies in the ROCm kernels. Different phases can select different policies. -/
inductive Q8Policy where
  | boundedDivision
  | boundedRefinement
  | qsa

/-- Kernel and arithmetic selection for one captured dispatch. -/
structure Dispatch where
  /-- Dispatched kernel symbol, including the row specialization. -/
  kernel : String
  /-- Weight codebook selected by the projection. -/
  codebook : ℕ
  /-- Captured capacity used to select the compiled body. -/
  rowCapacity : ℕ
  /-- Source reduction tree and its lane assignment. -/
  reductionOrder : String
  /-- K32 policy for the gain-applied trunk. -/
  normPublisher : Q8Policy
  /-- K32 policy for each activated bottleneck bank. -/
  bottleneckPublisher : Q8Policy
  /-- Descriptor specifying the device arithmetic modes. -/
  fpDescriptor : String

/-- Instruction evaluators from the selected body. The publisher can use either the
maximum or the published scale as its reciprocal operand. -/
structure Program (_selection : Dispatch) where
  /-- Rounded FP32 addition. -/
  add : Word → Word → Word
  /-- Rounded FP32 multiplication. -/
  mul : Word → Word → Word
  /-- Selected FP32 division, including its reciprocal implementation. -/
  div : Word → Word → Word
  /-- Selected FP32 square root. -/
  sqrt : Word → Word
  /-- Single-rounding multiply-add with the accumulator last. -/
  fma : Word → Word → Word → Word
  /-- Sigmoid applied after quarter-scaling the injection logit. -/
  writeSigmoid : Word → Word
  /-- Sigmoid program for the completed HC-up logit. -/
  readSigmoid : Word → Word
  /-- Selected evaluation of SiLU on a quarter-scaled split sum. -/
  siluQuarter : Word → Word
  /-- Maximum absolute word across the normalized K32 block. -/
  absmax : Block → Word
  /-- Convert to binary16 with ties to even and widen exactly to FP32. -/
  halfRNEWiden : Word → Word
  /-- Initial hardware estimate for the two-FMA reciprocal refinement. -/
  reciprocalEstimate : Word → Word
  /-- Form the rounded residual from input, primary scale and signed code. -/
  firstResidual : Word → Word → BitVec 8 → Word
  /-- Round a finite scaled value to the nearest integer, breaking ties to even. -/
  rne : Word → ℤ

variable {δ : Dispatch} {ι κ : Type*}

/-- Evaluate each instruction in its original operand order. -/
def NormTree.eval (p : Program δ) (v : ι → Word) : NormTree ι → Word
  | .leaf i => v i
  | .literal w => w
  | .add a b => p.add (a.eval p v) (b.eval p v)
  | .fma a b c => p.fma (a.eval p v) (b.eval p v) (c.eval p v)

/-- Replace every named cut leaf by its source expression. -/
def NormTree.plug (part : ι → NormTree κ) : NormTree ι → NormTree κ
  | .leaf i => part i
  | .literal w => .literal w
  | .add a b => .add (a.plug part) (b.plug part)
  | .fma a b c => .fma (a.plug part) (b.plug part) (c.plug part)

/-- Actual residual writer, including the gate and two separately rounded operations. -/
def written (p : Program δ) (old : TrunkRow) (logit : Fin 4 → Word)
    (completed : Fin 2560 → Word) : TrunkRow := fun (b, h) =>
  let gate := p.mul 0x40000000 (p.writeSigmoid (p.mul (logit b) 0x3e800000))
  p.add (old (b, h)) (p.mul gate (completed h))

/-- The FP32 store and reload copy all 32 bits. -/
def reload (w : Word) : Word := BitVec.ofNat 32 w.toNat

/-- Forwarding at the writer preserves every word. In real arithmetic the update is an
outer product, attaining rank one whenever both factors are nonzero. -/
theorem written_trunk_word_forwarding (p : Program δ) (old : TrunkRow)
    (logit : Fin 4 → Word) (completed : Fin 2560 → Word)
    {H : ℕ} (T : trunk H) (j : Fin 4 → ℝ) (y : Fin H → ℝ) :
    reload ∘ written p old logit completed = written p old logit completed ∧
    trunkWrite T j y = T + Matrix.vecMulVec j y ∧ (trunkWrite T j y - T).rank ≤ 1 ∧
    (j ≠ 0 → y ≠ 0 → (trunkWrite T j y - T).rank = 1) :=
  ⟨by funext i; simp [reload], (trunk_write_delta T j y).1, (trunk_write_delta T j y).2.2,
    trunk_write_rank_one T⟩

/-- A cut at actual subtrees preserves even a nonassociative ternary FMA. -/
theorem norm_tree_cut_exact (p : Program δ) (top : NormTree ι)
    (part : ι → NormTree κ) (v : κ → Word) :
    (top.plug part).eval p v = top.eval p (fun i => (part i).eval p v) := by
  induction top with
  | leaf | literal => rfl
  | add _ _ ha hb => simp only [NormTree.plug, NormTree.eval, ha, hb]
  | fma _ _ _ ha hb hc => simp only [NormTree.plug, NormTree.eval, ha, hb, hc]

/-- 1.0f / sqrtf(sum / 2560.0f + epsilon), with the selected division and sqrt. -/
def normalizationInverse (p : Program δ) (eps sum : Word) : Word :=
  p.div 0x3f800000 (p.sqrt (p.add (p.div sum 0x45200000) eps))

/-- Four inverse words per row. Each branch supplies its own complete valuation. -/
def inverses (p : Program δ) (eps : Word) (tree : NormTree ι)
    (v : Fin 4 → ι → Word) : Fin 4 → Word :=
  fun b => normalizationInverse p eps (tree.eval p (v b))

/-- Rebuild the rounded, gain-applied value from the written trunk. -/
def normalized (p : Program δ) (x gain : TrunkRow) (inv : Fin 4 → Word) : TrunkRow :=
  fun (b, h) => p.mul (p.mul (x (b, h)) (inv b)) (gain (b, h))

/-- Completing the selected reduction separately for every token and branch preserves all
four inverses and all 10,240 normalized words per token. -/
theorem branch_inverse_and_gain_exact {T : Type*} (p : Program δ) (eps : Word)
    (top : NormTree ι) (part : ι → NormTree (Fin 2560)) (x : T → TrunkRow) (gain : TrunkRow) :
    ∀ t, let v := fun b h => x t (b, h)
         let full := inverses p eps (top.plug part) v
         let cut := inverses p eps top (fun b i => (part i).eval p (v b))
         full = cut ∧ normalized p (x t) gain full = normalized p (x t) gain cut := by
  intro t
  dsimp only
  have h : inverses p eps (top.plug part) (fun b h => x t (b, h)) = _ :=
    funext fun b => congrArg (normalizationInverse p eps)
      (norm_tree_cut_exact p top part (fun h => x t (b, h)))
  exact ⟨h, congrArg (normalized p (x t) gain) h⟩

/-- Publish from the rounded normalized words. Clamp signed codes before storing their bytes. -/
def publishWith (p : Program δ) (policy : Q8Policy) (x : Block) : Packet :=
  let m := p.absmax x
  let scaled := p.mul m 0x3c010204 -- FP32 1/127
  let bounded := if m = 0 then 0x3f800000 else BitVec.ofNat 32 (min 0x477fe000 (max 0x33800000 scaled.toNat))
  let half := p.halfRNEWiden bounded
  let (s, inv) := match policy with
    | .boundedDivision => (half, p.div 0x3f800000 half)
    | .boundedRefinement =>
      let r := p.reciprocalEstimate half
      (half, p.fma (p.fma (half ^^^ 0x80000000) r 0x3f800000) r r)
    | .qsa => (scaled, if m = 0 then 0 else p.div 0x42fe0000 m)
  (s, fun i => BitVec.ofInt 8 (max (-127) (min 127 (p.rne (p.mul (x i) inv)))))

/-- The normalized-trunk K32 publication for this dispatch. -/
def publish (p : Program δ) := publishWith p δ.normPublisher

/-- P2b publishes the activated block, then the rounded residual against its actual
primary scale and signed codes. The selected body supplies the first residual arithmetic. -/
def publishBoth (p : Program δ) (x : Block) : Packet × Packet :=
  let emit := publishWith p δ.bottleneckPublisher
  let primary := emit x
  (primary, emit fun i => p.firstResidual (x i) primary.1 (primary.2 i))

/-- Packet equality includes the selected scale conversion, reciprocal and every code.
In the two-coordinate example raw maxima and square sums agree, but masking the first
coordinate with gain zero changes the gain-applied maximum. -/
theorem normalized_k32_publication_exact (p : Program δ) {x y : Block} (h : ∀ i, x i = y i) :
    publish p x = publish p y ∧
    ∀ a b γ : ℝ, 0 ≤ a → a < b → 0 < γ →
      max a b = max b a ∧ a^2 + b^2 = b^2 + a^2 ∧
      max (a * γ * 0) (b * γ * 1) ≠ max (b * γ * 0) (a * γ * 1) := by
  refine ⟨congrArg (publish p) (funext h), ?_⟩
  intro a b γ ha hab hγ
  refine ⟨max_comm .., add_comm .., ?_⟩
  simp only [mul_zero, mul_one, max_eq_right (mul_nonneg ha hγ.le),
    max_eq_right (mul_nonneg (ha.trans hab.le) hγ.le)]
  exact (mul_lt_mul_of_pos_right hab hγ).ne'

private def trunkBlock (x : TrunkRow) (k : Fin 320) : Block := fun i =>
  let c : Fin (320 * 32) := finProdFinEquiv (k, i)
  x (finProdFinEquiv.symm c)

/-- All row consumers, including guarded FP32 outputs, can observe the same written
trunk, completed inverses, gain-applied values and HC-down folds. Inactive slots keep
their previous contents. -/
theorem two_pass_hcdown_observations_exact {O : Type*} (p : Program δ) (eps : Word)
    (top : NormTree ι) (part : ι → NormTree (Fin 2560)) (old gain : TrunkRow)
    (logit : Fin 4 → Word) (y : Fin 2560 → Word)
    (gemm : (Fin 320 → Packet) → Fin 320 → Word)
    (consumers : TrunkRow → (Fin 4 → Word) → TrunkRow → (Fin 320 → Word) → O)
    (live : Bool) (previous : O) :
    let x := written p old logit y
    let stored := reload ∘ x
    let full := inverses p eps (top.plug part) (fun b h => stored (b,h))
    let cut := inverses p eps top (fun b i => (part i).eval p (fun h => x (b,h)))
    let observe := fun row inv packets =>
      if live then consumers row inv (normalized p row gain inv) (gemm packets) else previous
    observe stored full (fun k => publish p (trunkBlock (normalized p stored gain full) k)) =
      observe x cut (fun k => publish p (trunkBlock (normalized p x gain cut) k)) := by
  dsimp only
  have hs : reload ∘ written p old logit y = written p old logit y := by funext i; simp [reload]
  rw [hs]
  have h := branch_inverse_and_gain_exact p eps top part (fun _ : Unit => written p old logit y) gain ()
  dsimp only at h
  rw [h.1]

/-- Fold P2a split indices in increasing order, including the original +0 reset. -/
def splitSum (p : Program δ) {k : ℕ} (parts : Fin k → Fin 320 → Word) (r : Fin 320) : Word :=
  (List.finRange k).foldl (fun acc s => p.add acc (parts s r)) 0

/-- One owner can replay an entire 32-coordinate block. Raw words, activated words and
both packet banks agree with staged P2b whenever the original split partials agree. -/
theorem splitk_reduce_publish_exact (p : Program δ) {k : ℕ}
    (staged localPart : Fin k → Fin 320 → Word) (h : ∀ s r, staged s r = localPart s r)
    (b : Fin 10) :
    let raw := fun parts (i : Fin 32) => splitSum p parts (finProdFinEquiv (b, i))
    let activated := fun parts => p.siluQuarter ∘ raw parts
    raw staged = raw localPart ∧ activated staged = activated localPart ∧
      publishBoth p (activated staged) = publishBoth p (activated localPart) := by
  have he := funext fun s => funext (h s)
  subst localPart
  exact ⟨rfl, rfl, rfl⟩

/-- Four ordered branch FMAs followed by the final quarter multiply. -/
def mixed (p : Program δ) (logits n : Fin 4 → Word) : Word :=
  let step := fun acc b => p.fma (p.readSigmoid (logits b)) (n b) acc
  p.mul (step (step (step (step 0 0) 1) 2) 3) 0x3e800000

private noncomputable def readRow (z : Fin 4 → ℝ) : Matrix (Fin 1) (Fin 4) ℝ :=
  Matrix.of fun _ b => sigmoid (z b) / 4

private theorem read_rank (z : Fin 4 → ℝ) : (readRow z).rank = 1 := by
  let j := fun b => sigmoid (z b) / 4
  have hj : j ≠ 0 := fun h => (div_pos (sigmoid_mem_unit (z 0)).1 (by norm_num : (0:ℝ) < 4)).ne'
    (congrFun h 0)
  have hr := trunk_write_rank_one (0 : trunk 1) hj (one_ne_zero : (1 : Fin 1 → ℝ) ≠ 0)
  rw [← Matrix.rank_transpose]
  convert hr using 1
  congr 1
  ext b i
  simp [readRow, trunkWrite, j]

/-- Forwarding completed logits preserves the mixed words and their full K32 publication.
Frozen real logits give a rank-one channel row. Distinct channels read disjoint coordinates. -/
theorem ordered_four_branch_read_exact (p : Program δ) (logits n : Fin 32 → Fin 4 → Word)
    (z : Fin 4 → ℝ) :
    let forward := fun i => mixed p (logits i) (n i)
    let staged := fun i => mixed p (reload ∘ logits i) (n i)
    forward = staged ∧ publish p forward = publish p staged ∧ (readRow z).rank = 1 ∧
      ∀ h k : Fin 2560, h ≠ k →
        Disjoint (Set.range fun b : Fin 4 => (b,h)) (Set.range fun b : Fin 4 => (b,k)) := by
  dsimp only
  have h (i : Fin 32) : reload ∘ logits i = logits i := by funext b; simp [reload]
  simp only [h]
  refine ⟨trivial, trivial, read_rank z, ?_⟩
  rintro a b hab
  exact Set.disjoint_left.mpr fun _ ⟨_, e⟩ ⟨_, f⟩ => hab (congrArg Prod.snd (e.trans f.symm))

/-! ## Two-term Q8 and certified gating -/

private noncomputable def decoded (decode : Word → ℝ) (bank : Packet) (i : Fin 32) : ℝ :=
  decode bank.1 * (bank.2 i).toInt

/-- The decoded remainder includes both the error in forming the rounded first residual
and the error in its second quantization. -/
theorem published_two_term_remainder_identity (p : Program δ) (decode : Word → ℝ)
    (x : Block) (i : Fin 32) :
    let (primary, residual) := publishBoth p x
    let a := decoded decode primary i
    let b := decoded decode residual i
    let e := decode (p.firstResidual (x i) primary.1 (primary.2 i))
    let r := decode (x i) - a - b
    decode (x i) = a + b + r ∧ r = (decode (x i) - a - e) + (e - b) := by
  dsimp only
  constructor <;> ring

private def dot4 (weights codes : Fin 32 → BitVec 8) (acc : ℤ) (k : Fin 8) : ℤ :=
  acc + ∑ j : Fin 4, (weights (finProdFinEquiv (k,j))).toInt * (codes (finProdFinEquiv (k,j))).toInt

/-- Elide the eight integer residual dot4s. Passing the resulting integer zero through the
same FP continuation preserves even observable zero signs. -/
theorem zero_residual_dot4_elision (w : Fin 32 → BitVec 8) (bank : Packet)
    (hz : ∀ i, bank.2 i = 0) (finish : Word → ℤ → Word) (decode : Word → ℝ) :
    let acc := (List.finRange 8).foldl (dot4 w bank.2) 0
    acc = 0 ∧ finish bank.1 acc = finish bank.1 0 ∧
    (decode bank.1 = 0 → ∀ (weightScale : ℝ) (integerDot : ℤ),
      weightScale * decode bank.1 * integerDot = 0) := by
  have step (a : ℤ) (k : Fin 8) : dot4 w bank.2 a k = a := by simp [dot4, hz]
  have fold (ks : List (Fin 8)) (a : ℤ) : ks.foldl (dot4 w bank.2) a = a := by
    induction ks generalizing a with
    | nil => rfl
    | cons k ks ih => rw [List.foldl_cons, ih, step]
  exact ⟨fold _ _, congrArg (finish bank.1) (fold _ _), fun hs _ _ => by rw [hs, mul_zero, zero_mul]⟩

/-- The omitted decoded block effects satisfy the operator-norm bound, and a single row
satisfies Cauchy–Schwarz. Enclosing both actual pre-round values, with their FP errors,
in one verified rounding cell certifies identical output. -/
theorem residual_gate_energy_and_rounding_certificate {B E F C : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E] [NormedAddCommGroup F] [NormedSpace ℝ F]
    [PartialOrder C] (J : Finset B) (W : B → E →L[ℝ] F) (scale : B → ℝ) (codes : B → E)
    (w u : E) {round : ℝ → C} (hm : Monotone round) {lo hi x y : ℝ}
    (hx : x ∈ Set.Icc lo hi) (hy : y ∈ Set.Icc lo hi) (cell : round lo = round hi) :
    let d := fun b => scale b • codes b
    ‖∑ b ∈ J, W b (d b)‖ ≤ ∑ b ∈ J, ‖W b‖ * ‖d b‖ ∧
    |⟪w, u⟫_ℝ| ≤ ‖w‖ * ‖u‖ ∧ round x = round y := by
  dsimp only
  exact ⟨(norm_sum_le ..).trans (sum_le_sum fun b _ => (W b).le_opNorm _),
    abs_real_inner_le_norm w u, (HyperConnectionAndTerminalPrefill.rounding_cell_endpoints hm hx cell).trans
      (HyperConnectionAndTerminalPrefill.rounding_cell_endpoints hm hy cell).symm⟩

/-! ## The row-local Layer-0 prefix and the original causal suffix -/

/-- Both representations of the P3 residual read presented to the dense projections. -/
abbrev MixedRow := (Fin 2560 → Word) × (Fin 80 → Packet)

/-- Live prefix record. The additional payload can carry any requested intermediate words. -/
structure PrefixRow (q z heads : ℕ) (Extra : Type*) where
  /-- Retained Layer-0 trunk for the downstream residual writer. -/
  trunk : TrunkRow
  /-- Four injection-logit words for the subsequent write. -/
  injection : Fin 4 → Word
  /-- Projected QKV words before the causal convolution. -/
  qkv : Fin q → Word
  /-- Projected Z gate words. -/
  zGate : Fin z → Word
  /-- Raw per-head alpha projection. -/
  alpha : Fin heads → Word
  /-- Raw per-head beta projection. -/
  beta : Fin heads → Word
  /-- Additional words requested by live consumers. -/
  extra : Extra

/-- Weights and instruction schedules are fixed in these row-local stages. The type
parameters carry the selected P1 publications, split partials, P2b banks and live extras. -/
structure LayerZero (Token Norm Parts Banks Extra : Type*) (q z heads : ℕ) where
  /-- Look up the ordinary text embedding by token ID. -/
  embed : Token → Fin 2560 → Word
  /-- Normalize the four expanded branches and produce the selected publications. -/
  p1 : TrunkRow → Norm
  /-- Project the normalized row to its four injection logits. -/
  injection : Norm → Fin 4 → Word
  /-- Compute the HC-down partials with the captured split boundaries. -/
  p2a : Norm → Parts
  /-- Complete the split sums, apply the activation and publish both banks. -/
  p2b : Parts → Banks
  /-- Compute the per-branch HC-up read logits. -/
  p3 : Banks → TrunkRow
  /-- Fold the four sigmoid-gated branches and publish the mixed operands. -/
  residualRead : Norm → TrunkRow → MixedRow
  /-- Project the mixed row to the convolution inputs. -/
  qkv : MixedRow → Fin q → Word
  /-- Project the mixed row to the Z gate. -/
  zGate : MixedRow → Fin z → Word
  /-- Evaluate the alpha projection on the selected mixed operand. -/
  alpha : MixedRow → Fin heads → Word
  /-- Evaluate the beta projection on the selected mixed operand. -/
  beta : MixedRow → Fin heads → Word
  /-- Collect other requested prefix outputs before scatter. -/
  extra : Norm → Parts → Banks → TrunkRow → MixedRow → Extra

variable {Token N P K X : Type*} {q z heads : ℕ}

/-- Expand the embedding into four branches and execute through the last pre-convolution
publication. This evaluator takes a row of embeddings and has no access to history. -/
def LayerZero.prefix (s : LayerZero Token N P K X q z heads) (embedding : Fin 2560 → Word) :
    PrefixRow q z heads X :=
  let x : TrunkRow := fun (_, h) => embedding h
  let n := s.p1 x
  let parts := s.p2a n
  let banks := s.p2b parts
  let logits := s.p3 banks
  let mix := s.residualRead n logits
  ⟨x, s.injection n, s.qkv mix, s.zGate mix, s.alpha mix, s.beta mix, s.extra n parts banks logits mix⟩

/-- A single token function serves every ordinary text prompt, every row and every live
field through QKV, Z, alpha and beta. -/
theorem layer_zero_prefix_factors_through_token (s : LayerZero Token N P K X q z heads) :
    ∃ F : Token → PrefixRow q z heads X, ∀ (L : ℕ) (ids : Fin L → Token) (t : Fin L),
      s.prefix (s.embed (ids t)) = F (ids t) :=
  ⟨s.prefix ∘ s.embed, fun _ _ _ => rfl⟩

/-- Scatter any valid dictionary. Enumerating the image gives an injective dictionary
with at most L keys, including the empty prompt. -/
theorem layer_zero_unique_scatter_exact {R : Type*} [DecidableEq Token] {L U : ℕ}
    (ids : Fin L → Token) (F : Token → R) (key : Fin U → Token) (idx : Fin L → Fin U)
    (matchKey : ∀ t, key (idx t) = ids t) :
    (∀ t, F (key (idx t)) = F (ids t)) ∧
    let D := univ.image ids
    D.card ≤ L ∧ ∃ (keys : Fin D.card → Token) (index : Fin L → Fin D.card),
      Function.Injective keys ∧ ∀ t, keys (index t) = ids t := by
  refine ⟨fun t => congrArg F (matchKey t), ?_⟩
  let D := univ.image ids
  let e : D ≃ Fin D.card := Fintype.equivFinOfCardEq (Fintype.card_coe D)
  exact ⟨card_image_le.trans_eq (by simp), Subtype.val ∘ e.symm,
    fun t => e ⟨ids t, mem_image_of_mem ids (mem_univ t)⟩,
    Subtype.val_injective.comp e.symm.injective, fun t => congrArg Subtype.val (e.symm_apply_apply _)⟩

/-- The suffix receives all original positions and the same initial state. Compact and
full capacity specializations must each implement the named word function on live rows. -/
theorem layer_zero_batch_and_history_invariance {R S O : Type*} {L U : ℕ}
    (ids : Fin L → Token) (key : Fin U → Token) (idx : Fin L → Fin U)
    (matchKey : ∀ t, key (idx t) = ids t) (F : Token → R) (full : Fin L → R) (compact : Fin U → R)
    (hf : ∀ t, full t = F (ids t)) (hc : ∀ i, compact i = F (key i))
    (suffix : S → (Fin L → R) → O × S) (initial : S) :
    suffix initial (compact ∘ idx) = suffix initial full := by
  apply congrArg (suffix initial)
  funext t
  exact (hc _).trans ((congrArg F (matchKey t)).trans (hf t).symm)

private def visitedTiles (m B : ℕ) := (range m).filter fun j => B*j < m

private theorem tile_count (m B : ℕ) (hB : 0 < B) :
    (visitedTiles m B).card = (m + B - 1) / B := by
  have tile (j : ℕ) : B*j < m ↔ j < m ⌈/⌉ B :=
    lt_iff_lt_of_le_iff_le (ceilDiv_le_iff_le_mul hB).symm
  have he : visitedTiles m B = range (m ⌈/⌉ B) := by
    ext j
    simp only [visitedTiles, mem_filter, mem_range, ← tile]
    exact and_iff_right_of_imp fun hj => (Nat.le_mul_of_pos_left j hB).trans_lt hj
  rw [he, card_range, Nat.ceilDiv_eq_add_pred_div]

/-- Equal positive cost per useful row cancels in the work ratio. Unpacks visit each
nonempty row tile once. An MT16 tile gives 32 visits versus one in the 512-row example. -/
theorem layer_zero_work_and_unpack_quotient (L U c B : ℕ) (hu : 0 < U) (hc : 0 < c)
    (hB : 0 < B) (hle : U ≤ L) :
    c * L - c * U = c * (L - U) ∧
    (c * L : ℚ) / (c * U) = (L : ℚ) / U ∧
    let tiles := fun m => (visitedTiles m B).card
    tiles L = (L + B - 1) / B ∧ tiles U = (U + B - 1) / B ∧
    0 < tiles U ∧ c*L = c*U + c*(L-U) ∧ (512 : ℚ) / 1 = 512 ∧
    MTPTileAndThroughput.passes 512 16 / MTPTileAndThroughput.passes 1 16 = 32 := by
  refine ⟨(Nat.mul_sub ..).symm, ?_, tile_count L B hB, tile_count U B hB, ?_,
    by rw [← Nat.mul_add, Nat.add_sub_of_le hle], by norm_num, by decide⟩
  · field_simp
  · change 0 < (visitedTiles U B).card
    rw [tile_count _ _ hB]
    exact Nat.div_pos (by omega) hB

/-! ## Interface traffic, useful work and phase budgets -/

private def trunkBytes : ℕ := 4 * 2560 * 4
private def planeBytes : ℕ := 4 * 2560 + (4 * 2560 / 32) * 4
private def inverseBytes : ℕ := 4 * 4
private def downBankBytes : ℕ := 320 + (320 / 32) * 4

/-- FP32 trunk, single-Q8 codes and scales, inverse words, and both bottleneck banks. -/
theorem hc_boundary_packet_sizes :
    trunkBytes = 40960 ∧ planeBytes = 11520 ∧ inverseBytes = 16 ∧ 2 * downBankBytes = 720 := by
  decide

private def scanTable (m : ℕ) := [96, 94, 95].map (fun e => m * e * trunkBytes)

/-- A gross read per eligible endpoint. Erasing the PLE interruption leaves 94 internal
edges, or 95 with the terminal read. Table columns are in that same endpoint order
after the gross 96-occurrence column. -/
theorem eligible_scan_bytes_by_endpoint {I : Type*} (M : ℕ) (eligible : Finset I) :
    (∑ _ ∈ eligible, M * trunkBytes) = M * eligible.card * trunkBytes ∧
    (univ : Finset (Fin (48 * 2))).card = 96 ∧
    (univ.erase (1 : Fin 95)).card = 94 ∧ (univ.erase (1 : Fin 96)).card = 95 ∧
    scanTable 1 = [3932160, 3850240, 3891200] ∧
    scanTable 595 = [2339635200, 2290892800, 2315264000] ∧
    scanTable 2048 = [8053063680, 7885291520, 7969177600] := by
  refine ⟨by simp [mul_left_comm, mul_assoc], by simp, by simp,
    HCDeltaTrunkAndBranchCoding.direct_boundary_read_bytes.1, by decide, by decide, by decide⟩

/-- Counts of complete transfers of each typed payload. The visits count includes
one scale load per scale in each complete visit. -/
structure Transfers where
  /-- Number of complete FP32 trunk reads and writes. -/
  trunks : ℕ
  /-- Number of transfers of a four-word inverse record. -/
  inverses : ℕ
  /-- Number of complete SingleQ8 code and scale plane transfers. -/
  planes : ℕ

private def Transfers.bytes (t : Transfers) : ℕ :=
  t.trunks * trunkBytes + t.inverses * inverseBytes + t.planes * planeBytes

private def separate (d : ℕ) : Transfers := ⟨2, 1, 1 + d⟩
private def published (d : ℕ) : Transfers := ⟨1, 1, 1 + d⟩
private def inlineQ8 (d : ℕ) : Transfers := ⟨1 + d, 1 + d, 0⟩

/-- Publishing from the writer avoids a scan. Local regeneration trades publication
for repeated trunk and inverse reads. Signed savings expose the five-visit increase. -/
theorem q8_publication_vs_prologue_bytes (d : ℕ) :
    (separate d).bytes = 2 * trunkBytes + inverseBytes + (1+d) * planeBytes ∧
    (published d).bytes = trunkBytes + inverseBytes + (1+d) * planeBytes ∧
    (inlineQ8 d).bytes = trunkBytes + inverseBytes + d * (trunkBytes + inverseBytes) ∧
    ((separate d).bytes : ℤ) - (published d).bytes = 40960 ∧
    ((separate d).bytes : ℤ) - (inlineQ8 d).bytes = 52480 - 29456 * (d : ℤ) ∧
    ((published d).bytes : ℤ) - (inlineQ8 d).bytes = 11520 - 29456 * (d : ℤ) ∧
    [separate 1, published 1, inlineQ8 1].map Transfers.bytes = [104976,64016,81952] ∧
    ((separate 1).bytes : ℤ) - (inlineQ8 1).bytes = 23024 ∧
    ((published 1).bytes : ℤ) - (inlineQ8 1).bytes = -17936 ∧
    [separate 5, published 5, inlineQ8 5].map Transfers.bytes = [151056,110096,245856] := by
  simp only [separate, published, inlineQ8, Transfers.bytes, trunkBytes, inverseBytes, planeBytes]
  push_cast
  exact ⟨trivial, trivial, by ring, by ring, by ring, by ring, by decide, by decide, by decide, by decide⟩

/-- Removing the global split-partial round trip leaves the selected raw/activated
outputs and both published banks. GDN and HC-FFN use six splits, and short QSA uses twelve. -/
theorem splitk_partial_roundtrip_bytes (k live : ℕ) (keepRaw keepActivated : Bool) :
    let trip := fun n => 2 * 4 * 320 * n
    let retained := 2 * downBankBytes + (if keepRaw then 320*4 else 0) +
      (if keepActivated then 320*4 else 0)
    trip k = 2560*k ∧ trip 6 = 15360 ∧ trip 12 = 30720 ∧
    trip (if live ≤ 128 then 12 else 6) = (if live ≤ 128 then 30720 else 15360) ∧
    2 * downBankBytes = 720 ∧ 320 * 4 = 1280 ∧ trip k + retained - retained = 2560*k := by
  refine ⟨rfl, rfl, rfl, ?_, rfl, rfl, Nat.add_sub_cancel ..⟩
  split <;> rfl

/-- Eight packed residual dots per output. The additive clock model charges both
equal-cost streams, the actually avoided fraction of one stream, and the gate cost. -/
theorem gated_residual_dot4_work {T : Type*} (J : Finset (T × Fin 10)) (α p gate : ℚ) :
    let perBlock := 8 * 10240
    let both := (35.86 : ℚ) * α
    let remaining := (35.86 - both) + both/2 + (1-p)*both/2 + gate
    perBlock = 81920 ∧ 2 * 10 * perBlock = 1638400 ∧
    (∑ _ ∈ J, perBlock) = 81920 * J.card ∧ 35.86 - remaining = 35.86*α*p/2 - gate := by
  refine ⟨rfl, rfl, ?_, by ring⟩
  simp [mul_comm]

/-- Four phase clocks and their corresponding roofs in hundredths of a millisecond.
The positive ratio is bracketed tightly enough to round to 1.18460. -/
theorem mi50_four_phase_budget :
    let time : ℕ := 3586 + 1813 + 1383 + 219
    let roof : ℕ := 3213 + 1506 + 1076 + 115
    time = 7001 ∧ roof = 5910 ∧ time - roof = 1091 ∧
    (time : ℚ) / roof = 7001/5910 ∧ (time : ℚ) / roof ∈ Set.Ioo 1.18460 1.184605 := by
  norm_num

/-- A serial speedup exceeds one exactly when the removed time exceeds the added time.
The example deletes P1 and P2b at zero replacement cost within the four measured buckets. -/
theorem hc_speedup_break_even (T s a : ℚ) (hT : 0 < T) (h : 0 < T-s+a) :
    0 < T/(T-s+a) ∧ (1 < T/(T-s+a) ↔ a < s) ∧
    (70.01 : ℚ) - 13.83 - 2.19 = 53.99 ∧
    (70.01 : ℚ)/53.99 = 7001/5399 ∧ (70.01 : ℚ)/53.99 ∈ Set.Ioo 1.29672 1.296725 := by
  refine ⟨div_pos hT h, ?_, by norm_num, by norm_num, by norm_num⟩
  rw [lt_div_iff₀ h, one_mul]
  constructor <;> intro hlt <;> linarith

/-- Read-event observation under a coherent memory protocol. A visible write is to the
read's address and has been published to the reader. Times index distinct events. -/
structure ReadTrace (R : Type*) where
  /-- Event index of each live consumer load. -/
  time : R → ℕ
  /-- Writes to the load address visible under the memory protocol. -/
  visible : R → ℕ → Prop
  /-- Write event from which the load takes its value. -/
  source : R → ℕ
  /-- Word published by a write event. -/
  word : ℕ → Word
  /-- The observed write precedes its load. -/
  before : ∀ r, source r < time r
  /-- The observed write is visible to the load. -/
  sees : ∀ r, visible r (source r)
  /-- A load observes the latest preceding visible write. -/
  latest : ∀ r i, i < time r → visible r i → i ≤ source r

/-- A join-free trace simulates the baseline on all live reads when each intended
write is visible in time and scratch has no intervening visible writer. Net joins
removed is a signed count of executed events. -/
theorem grid_join_elision_requires_readiness {R O : Type*} (trace : ReadTrace R)
    (producer : R → ℕ) (baseline : R → Word) (writtenWord : ∀ r, trace.word (producer r) = baseline r)
    (ready : ∀ r, producer r < trace.time r) (visible : ∀ r, trace.visible r (producer r))
    (noReuse : ∀ r i, producer r < i → i < trace.time r → ¬ trace.visible r i)
    (observe : (R → Word) → O) (kept removed added : ℕ) :
    observe (trace.word ∘ trace.source) = observe baseline ∧
    ((kept + removed : ℕ) : ℤ) - (kept + added : ℕ) = (removed : ℤ) - added := by
  refine ⟨congrArg observe (funext fun r => ?_), by push_cast; ring⟩
  have h := trace.latest r _ (ready r) (visible r)
  have he : trace.source r = producer r := le_antisymm (le_of_not_gt fun hn =>
    noReuse r _ hn (trace.before r) (trace.sees r)) h
  exact (congrArg trace.word he).trans (writtenWord r)

/-! ## Finite rounding witnesses and performance limits -/

/-- First three coordinates followed by a constant tail, in the actual 32-lane block. -/
private def lanes {A : Type*} (a b c tail : A) (i : Fin 32) : A :=
  if i = 0 then a else if i = 1 then b else if i = 2 then c else tail

private theorem map_lanes {A B : Type*} (f : A → B) (a b c d : A) :
    (fun i => f (lanes a b c d i)) = lanes (f a) (f b) (f c) (f d) := by
  funext i
  unfold lanes
  split_ifs <;> rfl

private theorem map_lanes_eq {A B : Type*} (f : A → B) {a b c d : A} {w x y z : B}
    (ha : f a = w) (hb : f b = x) (hc : f c = y) (hd : f d = z) :
    (fun i => f (lanes a b c d i)) = lanes w x y z := by rw [map_lanes, ha, hb, hc, hd]

private def blockMax (x : Fin 32 → ℚ) := univ.sup' univ_nonempty fun i => |x i|

private theorem lanes_max (a b c m : ℚ) (ha : |a| ≤ m) (hb : |b| ≤ m) (hc : |c| ≤ m)
    (attain : |a| = m ∨ |b| = m) : blockMax (lanes a b c 0) = m := by
  apply le_antisymm
  · apply sup'_le _ _ _
    intro i _
    unfold lanes
    split_ifs <;> first | assumption | simpa using (abs_nonneg a).trans ha
  · rcases attain with h | h
    · exact le_sup'_of_le (fun i => |lanes a b c 0 i|) (mem_univ (0 : Fin 32)) (show m ≤ |lanes a b c 0 0| by simpa [lanes] using h.ge)
    · exact le_sup'_of_le (fun i => |lanes a b c 0 i|) (mem_univ (1 : Fin 32)) (show m ≤ |lanes a b c 0 1| by simpa [lanes] using h.ge)

/-- Encode a positive, already rounded, normal binary32 value or positive zero. -/
private def positiveBits (x : ℚ) : Word :=
  if x = 0 then 0 else
    let guess : ℤ := (x.num.natAbs.log2 : ℤ) - x.den.log2
    let e := if x < 2^guess then guess - 1 else guess
    let fraction := ((x / 2^e - 1) * 2^23).floor.toNat
    BitVec.ofNat 32 ((e + 127).toNat * 2^23 + fraction)

/-- Grouped ROCm scale precursor, bounded half conversion, then exact widening. -/
private def groupedScale (m : ℚ) : ℚ :=
  roundFiniteBinary 10 (-24) (min 65504 (max (2^(-24 : ℤ) : ℚ)
    (if m = 0 then 1 else roundBinary32 (m * roundBinary32 (1/127)))))

private def groupedCode (s x : ℚ) : ℤ :=
  max (-127) (min 127 (nearestEven (roundBinary32 (x * roundBinary32 (1/s)))))

private def groupedResidual (s x : ℚ) : ℚ :=
  roundBinary32 (x - roundBinary32 (s * groupedCode s x))

/-- Evaluate the bounded-half publisher twice, including the first residual's rounded
multiply and subtraction. The second unit-weight output loses 16383/32768 when gated,
and the third coordinate still has a nonzero remainder after both banks. -/
theorem nonzero_residual_and_remainder_witness :
    let x := lanes (127 : ℚ) (1/2) (1/4096) 0
    let s := groupedScale (blockMax x)
    let e := fun i => groupedResidual s (x i)
    let u := groupedScale (blockMax e)
    let a := fun i => groupedCode s (x i)
    let b := fun i => groupedCode u (e i)
    s = 1 ∧ a = lanes 127 0 0 0 ∧ u = 129/32768 ∧ b = lanes 0 127 0 0 ∧
    (s * a 1 + u * b 1) - s * a 1 = 16383/32768 ∧
    x 2 - s * a 2 - u * b 2 = 1/4096 ∧
    (positiveBits s, positiveBits u) = (0x3f800000, 0x3b810000) ∧
    groupedScale 0 = 1 ∧ roundBinary32 (0 * roundBinary32 (1/127)) = 0 := by
  let x := lanes (127 : ℚ) (1/2) (1/4096) 0
  let e := lanes (0 : ℚ) (1/2) (1/4096) 0
  have hs : groupedScale (blockMax x) = 1 := by
    rw [show blockMax x = 127 from lanes_max _ _ _ _ (by norm_num) (by norm_num) (by norm_num) (by norm_num)]
    decide +kernel
  have he : (fun i => groupedResidual 1 (x i)) = e := by
    apply map_lanes_eq <;> decide +kernel
  have hu : groupedScale (blockMax e) = 129/32768 := by
    rw [show blockMax e = 1/2 from lanes_max _ _ _ _ (by norm_num) (by norm_num) (by norm_num) (by norm_num)]
    decide +kernel
  have ha : (fun i => groupedCode 1 (x i)) = lanes 127 0 0 0 := by
    apply map_lanes_eq <;> decide +kernel
  have hb : (fun i => groupedCode (129/32768) (e i)) = lanes 0 127 0 0 := by
    apply map_lanes_eq <;> decide +kernel
  change let s := groupedScale (blockMax x)
         let r := fun i => groupedResidual s (x i)
         let u := groupedScale (blockMax r)
         let a := fun i => groupedCode s (x i)
         let b := fun i => groupedCode u (r i)
         s = 1 ∧ a = _ ∧ u = _ ∧ b = _ ∧ _ ∧ _
  dsimp only
  rw [hs, he, hu]
  have point (i) := congrFun he i
  simp only [point]
  exact ⟨trivial, ha, trivial, hb, by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel, by decide +kernel⟩

/-- In the binade [1,4) of these two radicands the square root has spacing 2^-23.
Integer square root locates its lower neighbor. Comparing the squared midpoint with
the radicand rounds the root to nearest even without using machine floating point. -/
private def sqrtOneToFour (x : ℚ) : ℚ :=
  let ticks := x * 2^46
  let k : ℕ := ticks.floor.toNat.sqrt
  let twiceMid : ℚ := 2*k + 1
  let up := twiceMid^2 < 4*ticks ∨ (twiceMid^2 = 4*ticks ∧ k % 2 = 1)
  ((k : ℚ) + (if up then 1 else 0)) / 2^23

private def fixtureInverse (sum : ℕ) : ℚ :=
  let m := roundBinary32 ((sum : ℚ) / 2560)
  let a := roundBinary32 (m + roundBinary32 (1/1000000))
  roundBinary32 (1 / sqrtOneToFour a)

private theorem fixture_inverse_eq (s : ℕ) (m a root result : ℚ)
    (hm : roundBinary32 ((s : ℚ) / 2560) = m)
    (ha : roundBinary32 (m + 8796093/8796093022208) = a)
    (hr : sqrtOneToFour a = root) (hi : roundBinary32 (1 / root) = result) :
    fixtureInverse s = result := by
  rw [fixtureInverse, hm, show roundBinary32 (1/1000000) = 8796093/8796093022208 by decide +kernel,
    ha, hr, hi]

private theorem fixture_ones : fixtureInverse 2560 = 2097151/2097152 := by
  apply fixture_inverse_eq _ 1 (1048577/1048576) (2097153/2097152) <;> decide +kernel

private theorem fixture_changed : fixtureInverse 6655 = 162587/262144 := by
  apply fixture_inverse_eq _ (1331/512) (2725889/1048576) (6762605/4194304) <;> decide +kernel

private def branchSquares (x : Fin 4 × Fin 2560 → ℕ) (b : Fin 4) : ℕ :=
  ∑ h, (x (b,h))^2

/-- Change an arbitrary unseen coordinate from one to 64. All square sums and their
intermediates are exact small integers. For unit gain at the observed coordinate, the
two completed inverse and normalized words differ. Every other branch is independent. -/
theorem branch_norm_streaming_obstruction (seen : Finset (Fin 2560)) (b : Fin 4)
    (h u : Fin 2560) (observed : h ∈ seen) (unseen : u ∉ seen) :
    let base := fun _ : Fin 4 × Fin 2560 => 1
    let changed := fun i : Fin 4 × Fin 2560 => if i = (b,u) then 64 else 1
    let inv := fun row br => fixtureInverse (branchSquares row br)
    let atRead := fun row => positiveBits (roundBinary32 (roundBinary32 (row (b,h) * inv row b) * 1))
    (∀ i ∈ seen, base (b,i) = changed (b,i)) ∧
    positiveBits (inv base b) = 0x3f7ffff8 ∧ positiveBits (inv changed b) = 0x3f1ec6c0 ∧
    atRead base ≠ atRead changed ∧
    (∀ other, other ≠ b → inv base other = inv changed other) ∧
    ∀ J : Finset (Fin 2560), let subtotal := ∑ i ∈ J, changed (b,i)^2
                            roundBinary32 subtotal = subtotal := by
  let changed := fun i : Fin 4 × Fin 2560 => if i = (b,u) then 64 else 1
  have hb (br : Fin 4) : branchSquares (fun _ => 1) br = 2560 := by simp [branchSquares]
  have hc : branchSquares changed b = 6655 := by
    have square (i : Fin 2560) : (changed (b,i))^2 = 1 + (if i = u then 4095 else 0) := by
      by_cases hi : i = u <;> simp [changed, hi]
    simp [branchSquares, square, sum_add_distrib]
  have agree (i) (hi : i ∈ seen) : changed (b,i) = 1 := by
    have hn : i ≠ u := fun eq => unseen (eq ▸ hi)
    simp [changed, hn]
  have ho (br : Fin 4) (hne : br ≠ b) : branchSquares changed br = 2560 := by
    simp [branchSquares, changed, hne]
  refine ⟨fun i hi => (agree i hi).symm, ?_, ?_, ?_, ?_, ?_⟩
  · change positiveBits (fixtureInverse (branchSquares (fun _ => 1) b)) = _
    rw [hb, fixture_ones]; decide +kernel
  · change positiveBits (fixtureInverse (branchSquares changed b)) = _
    rw [hc, fixture_changed]; decide +kernel
  · change positiveBits (roundBinary32 (roundBinary32 (1 * fixtureInverse (branchSquares _ b)) * 1)) ≠
      positiveBits (roundBinary32 (roundBinary32 (changed (b,h) * fixtureInverse (branchSquares changed b)) * 1))
    rw [hb, hc, fixture_ones, fixture_changed, agree h observed]
    decide +kernel
  · intro br hne
    change fixtureInverse (branchSquares _ br) = fixtureInverse (branchSquares changed br)
    rw [hb, ho br hne]
  · intro J
    let n := ∑ i ∈ J, changed (b,i)^2
    have small : n ≤ 6655 := (sum_le_sum_of_subset (subset_univ J)).trans_eq hc
    have exactInt := CanonicalDecodeDAGAndExactMoE.signed_int8_dot_widths.2.2.2.2.2.2.2 (n : ℤ)
      (show (n : ℤ).natAbs ≤ 524288 by simpa using small.trans (by decide : 6655 ≤ 524288))
    exact_mod_cast exactInt

/-- The current P3 result stays fixed. With old trunk and injection logit zero the gate
is one, so a completed block output equal to a basis vector changes the next write. -/
theorem hc_up_cannot_determine_next_write {A : Type*} (current : A) (h : Fin 2560) :
    let gate := 2 * sigmoid (0 / 4)
    let next := fun (y : Fin 2560 → ℝ) => trunkWrite 0 (fun _ => gate) y
    let unit := fun i => if i = h then (1 : ℝ) else 0
    let fpWrite := fun (y : Fin 2560 → ℚ) i =>
      positiveBits (roundBinary32 (0 + roundBinary32 (1 * y i)))
    gate = 1 ∧ next 0 ≠ next unit ∧
    (¬ ∃ predict : A → trunk 2560, ∀ y, predict current = next y) ∧
    fpWrite 0 h = 0 ∧ fpWrite (fun i => if i = h then 1 else 0) h = 0x3f800000 ∧
    ¬ ∃ predict : A → Fin 2560 → Word, ∀ y, predict current = fpWrite y := by
  dsimp only
  have hg : 2 * sigmoid (0 / 4) = 1 := by norm_num [sigmoid]
  have ne : trunkWrite 0 (fun _ => 2 * sigmoid (0 / 4)) (0 : Fin 2560 → ℝ) ≠
      trunkWrite 0 (fun _ => 2 * sigmoid (0 / 4)) (fun i => if i = h then 1 else 0) := by
    intro he
    have eq := congrArg (fun t : trunk 2560 => t 0 h) he
    rw [hg] at eq
    simp [trunkWrite] at eq
  refine ⟨hg, ne, fun ⟨_, hp⟩ => ne ((hp 0).symm.trans (hp _)), ?_, ?_, ?_⟩
  · change positiveBits (roundBinary32 (0 + roundBinary32 (1*0))) = 0
    decide +kernel
  · simp only [↓reduceIte]
    decide +kernel
  · rintro ⟨_, hp⟩
    have eq := congrFun ((hp 0).symm.trans (hp (fun i => if i = h then 1 else 0))) h
    simp only [Pi.zero_apply, ↓reduceIte] at eq
    exact (by decide +kernel : positiveBits (roundBinary32 (0 + roundBinary32 (1*0))) ≠
      positiveBits (roundBinary32 (0 + roundBinary32 (1*1)))) eq

/-- Finite binary32 evaluation of x / (1 + exp(-x)), given the rounded exponential. -/
private def convSiluBits (x expNeg : ℚ) : Word :=
  positiveBits (roundBinary32 (x / roundBinary32 (1 + expNeg)))

/-- Oldest-to-current taps (0,0,1,0) select the immediately preceding projected one.
After the history shift and SiLU, two occurrences of the same token have distinct outputs.
Taking those outputs as the next layer's input rules out a token-only factorization. -/
theorem causal_conv_breaks_token_quotient {Token : Type*} (token : Token) :
    let conv := fun (state : ℝ × ℝ × ℝ) (x : ℝ) =>
      0 * state.1 + 0 * state.2.1 + 1 * state.2.2 + 0 * x
    let shift := fun (s : ℝ × ℝ × ℝ) (x : ℝ) => (s.2.1, s.2.2, x)
    let zero : ℝ × ℝ × ℝ := (0,0,0)
    let a := conv zero 1
    let b := conv (shift zero 1) 1
    let silu := fun x => x * sigmoid x
    a = 0 ∧ b = 1 ∧ silu a ≠ silu b ∧
      (¬ ∃ F : Token → ℝ, F token = silu a ∧ F token = silu b) ∧
      let e : ℚ := 6171993/16777216
      |Real.exp (-1) - (e : ℝ)| < 2^(-26 : ℤ) ∧
      convSiluBits 0 1 = 0 ∧ convSiluBits 1 e = 0x3f3b26a8 := by
  have ne : (0 : ℝ) ≠ sigmoid 1 := (sigmoid_mem_unit 1).1.ne
  have cell : |Real.exp (-1) - 6171993/16777216| < (2 : ℝ)^(-26 : ℤ) := by
    rw [Real.exp_neg, inv_eq_one_div, abs_lt]
    have hlo := one_div_lt_one_div_of_lt (by norm_num : (0 : ℝ) < 2.7182818283) Real.exp_one_gt_d9
    have hhi := one_div_lt_one_div_of_lt (Real.exp_pos 1) Real.exp_one_lt_d9
    norm_num at hlo hhi ⊢
    constructor <;> linarith
  refine ⟨by norm_num, by norm_num, by simpa using ne, ?_, by simpa only [Rat.cast_div, Rat.cast_ofNat] using cell,
    by decide +kernel, by decide +kernel⟩
  simpa using (show ¬ ∃ F : Token → ℝ, F token = 0 ∧ F token = sigmoid 1 from
    fun ⟨_, ha, hb⟩ => ne (ha.symm.trans hb))

/-- Ideal row-linear time with free scatter and measured eligible prefix share f.
A 1/48 share and the proposed prompt interval are explicit model assumptions. -/
theorem benchmark_ratio_and_layer_share (T f r : ℚ) (timePos : 0 < T) :
    let speed := fun share ratio : ℚ => 1 / (1-share*(1-ratio))
    T / ((T - T*f) + T*f*r) = speed f r ∧
    1 / (1/512 : ℚ) = 512 ∧ speed (1/48) (1/512) = 24576/24065 ∧
    (r ∈ Set.Icc (1/4) (3/5) →
      1/r ∈ Set.Icc (5/3) 4 ∧ speed (1/48) r ∈ Set.Icc (120/119) (64/63)) := by
  refine ⟨?_, by norm_num, by norm_num, ?_⟩
  · rw [show T - T*f + T*f*r = T*(1-f*(1-r)) by ring, div_mul_eq_div_div, div_self timePos.ne']
  intro prompt
  obtain ⟨lo, hi⟩ := prompt
  have hr : 0 < r := by linarith
  have hd : 0 < 1 - 1/48*(1-r) := by linarith
  exact ⟨⟨(le_div_iff₀ hr).mpr (by linarith), (div_le_iff₀ hr).mpr (by linarith)⟩,
    ⟨(le_div_iff₀ hd).mpr (by linarith), (div_le_iff₀ hd).mpr (by linarith)⟩⟩

/-- VGPR-only resident wave64 ceiling with allocation in groups of four registers. -/
def vgprWaves (v : ℕ) := min 10 (256 / (4 * ((v + 3) / 4)))

/-- The 65–84 register tier permits three waves per SIMD. Relative to four waves,
ten percent less work still takes longer in the stated latency-hiding model. -/
theorem gfx906_vgpr_cliff_and_loss_witness (v : ℕ) (C C' : ℚ) (h : 0 < C) :
    vgprWaves 60 = 4 ∧ vgprWaves 64 = 4 ∧
    (65 ≤ v → v ≤ 84 → vgprWaves v = 3) ∧ vgprWaves 85 = 2 ∧
    (C / 4 < C' / 3 ↔ 3/4 < C'/C) ∧ C / 4 < (9/10 * C) / 3 := by
  refine ⟨rfl, rfl, ?_, rfl, ?_, by linarith⟩
  · intro lo hi
    interval_cases v <;> rfl
  · rw [lt_div_iff₀ h]
    constructor <;> intro hlt <;> linarith

end MLResearch.MI50HyperConnectionFusion
