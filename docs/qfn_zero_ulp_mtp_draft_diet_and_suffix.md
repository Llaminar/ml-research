# Track 77 · A 0-ULP target with a cheaper MTP draft loop

On two RTX 3090s, the fifteen draft head reads and fifteen active `blk.48` reads account for **5,392,942,080 bytes per GPU** in a fixed-15 transaction. That is **2.56×** the nominal 2.11 GB/GPU routed-expert bank of the 48-layer verifier. Moving the draft to a 32,768-row head and a Q4_0, top-4 predictor gives a modeled **18.456 ms** transaction against the measured **24.22 ms** baseline. It wins if mean emitted tokens per transaction retain **more than 76.202%** of baseline (threshold rounded). Greedy output identity holds at *every* acceptance rate, including zero. [Silicon audit](qfn_empirical_trained_qfn_mi50_audit.md#L688) · [Byte proof](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L191) · [Break-even proof](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L224)

## What the hardware measurements price

| Operation on 2×RTX 3090, UD-IQ1_S | Time per f15 transaction | Interpretation |
|---|---:|---|
| 48-layer verifier GV_HCFFN | 7.586 ms | 31.3% of total time. The Track 77 traffic comparison uses about 68 distinct active experts/layer and about 2.11 decimal GB/rank. |
| 15 draft Q6_K heads, M=1 | 4.521 ms | 301.4 µs per hop for 260,736,000 B/rank, about 865 GB/s or 98.8% of the 875.3 GB/s peak. |
| All heads, including one M=16 verifier head | 4.647 ms trace / 4.92 ms floor note | The extra head accounts for 0.126 / 0.399 ms under the respective accounting. |
| 15 draft blocks | 2.55 ms floor note / 3.585 ms trace | 10.5% / 14.8% of 24.22 ms. |
| PeerPush | 1.98 ms for 127 pushes in the floor note / 4.331 ms in the trace | Both figures include communication outside the accelerated draft kernels. |

The floor note totals 9.45 ms for the whole head, block and 127-push grouping. The trace-based draft head and block subtotal is **8.106 ms**, or **33.47%** of elapsed time. A draft share of up to roughly 0.4 ms of critical-path PeerPush would bring this to the quoted **~8.1–8.5 ms (~33–35%)** budget. The audit reports aggregate PeerPush time. The sweeps credit zero PeerPush savings and place the whole remaining **16.114 ms** in the fixed term, including target verification and communication. [Audit §7.5 floor note](qfn_empirical_trained_qfn_mi50_audit.md#L390) · [Audit §8.5 trace](qfn_empirical_trained_qfn_mi50_audit.md#L690)

## A. What the verifier commits

Let $t(s)$ return the deterministic native target argmax and its vector of binary32 words on prefix $s$. For proposals $d_0,\ldots,d_{D-1}$, start at $s$ and compare each $d_i$ with $t(s {+\!+} d_{<i})$. If $a$ consecutive proposals agree, emit those $a$ IDs and the target ID on $s {+\!+} d_{<a}$. This final row is a correction on mismatch and a bonus when $a=D$. An empty proposal list emits one target row. [Longest matching prefix](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L40) · [Correction transaction](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L53)

The induction carries the actual prefix. At a match, appending the proposed ID produces exactly the serial successor state, so the induction hypothesis applies to the remaining proposals. At the first mismatch both executions return the same target row and this transaction stops. The conclusion is list equality of **(token ID, complete native-word vector)** over $a+1$ positions. Concatenating transactions proves the result for ordinary, fixed and adaptive depths. With a serial-equivalent target, the final greedy token buffer satisfies `memcmp == 0` against `--no-mtp`. EOS and an output budget select the same cut of this common sequence. [Strong prefix equivalence](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L65) · [Schedule invariance](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L105)

For stochastic verification, condition on the prefix and proposal state. Write $p_v,q_v$ for the fully processed target and proposal laws. Given a sampled $v$ with $q_v>0$, accept with probability $\min(1,p_v/q_v)$. This delivers mass $u_v=\min(p_v,q_v)$. The aggregate rejection probability is $Z=1-\sum_v u_v=\sum_v (p_v-q_v)_+$. On rejection draw from $(p_v-q_v)_+/Z$. Thus each token receives $u_v+(p_v-q_v)_+=p_v$. If $Z=0$ every deficit vanishes and the residual branch is unreachable. Iteration gives the target path law under prefix-dependent dispatch. Independent random streams can realize different paths. [Accepted mass](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L131) · [Residual normalizer](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L146) · [Stochastic marginal](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L150)

## B. The active-weight ledger

The suite reads `package_b_moe_router_experts_lmhead.static_weights.mtp_blk48_static.tensors`, `static_weights.lmhead_static` and the sibling `final_norm_and_lmhead`. The file describes a UD-Q4_K_XL CPU capture and the shared Q8_0 predictor. The RTX timing is for UD-IQ1_S with a Q6_K head. Combining the two uses the measured head format and the profiled predictor dimensions. All byte units below are decimal, count one cold read of each active operand, and exclude cache/state, activations, padding, allocator overhead and communication. [Numerical profile](qfn_live_numerical_profile_q4kxl.json) · [Capture protocol](qfn_empirical_trained_qfn_mi50_audit.md#L700) · [Profile loader and ledger](../qfn_zero_ulp_mtp_draft_diet_experiments.py#L44)

| Active group | Tensor count and membership after `blk.48.` | TP1 B/hop | TP2 B/rank/hop | TP4 B/rank/hop |
|---|---|---:|---:|---:|
| Routed, top-10 | 3 · `ffn_{down,gate,up}_exps`, ten of 512 slices | 52,224,000 | 26,112,000 | 13,056,000 |
| Shared | 4 · `ffn_{down,gate,up}_shexp` and scalar-gate vector `ffn_gate_inp_shexp` | 5,232,640 | 2,621,440 | 1,315,840 |
| Attention | 6 · `attn_{q,k,v,output}` and `attn_{q,k}_norm` | 52,922,368 | 26,462,208 | 13,232,128 |
| Replicated HC | 11 · `hc_{attn,ffn}_{down,up,inject,norm}` and `nextn.hc_head_{down,up,norm}` | 21,099,520 | 21,099,520 | 21,099,520 |
| NextN input mix | 3 · `nextn.{eh_proj,enorm,hnorm}` | 13,977,600 | 13,977,600 | 13,977,600 |
| Router and indexer | 5 · `ffn_gate_inp` and `indexer.{k_proj,q_proj,k_norm,q_norm}` | 8,520,704 | 8,520,704 | 8,520,704 |
| **Total** | **32 · 19 Q8_0, 11 F32, 2 BF16** | **153,976,832** | **98,793,472** | **71,201,792** |

The TP policy shards the routed, shared and attention **Q8 matrices** evenly. It replicates HC, the NextN input projection, all norms and gates, and the indexer. The six groups include their associated small tensors. For example, attention matrices alone cost 52,920,320 B and their two F32 norms add 2,048 B. The routed term is $10\times3\times640\times2560\times34/32$ B. Keeping $k'$ experts saves $(10-k')\times5,222,400$ Q8 bytes before sharding. The nominal 2.11 GB verifier denominator describes the mixed-format verifier's active bank. The predictor JSON provides exact operands for the numerator. [Active tensor arithmetic](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L175) · [TP and fifteen-hop arithmetic](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L191)

| Predictor reprojection and routed count | TP1 B | TP2 B/rank | TP4 B/rank |
|---|---:|---:|---:|
| Q8_0, 10 | 153,976,832 | 98,793,472 | 71,201,792 |
| Q8_0, 6 | 133,087,232 | 88,348,672 | 65,979,392 |
| Q8_0, 4 | 122,642,432 | 83,126,272 | 63,368,192 |
| Q4_0, 10 | 85,614,592 | 56,399,872 | 41,792,512 |
| Q4_0, 6 | 74,555,392 | 50,870,272 | 39,027,712 |
| Q4_0, 4 | 69,025,792 | 48,105,472 | 37,645,312 |

Q4_0 changes each eligible 32-weight packet from 34 B to 18 B. The 8,707,072 B of F32 and BF16 operands stay at their profiled sizes. The suite cross-checks the per-tensor calculation against a separate closed-form sum for all 18 format, routing and TP combinations. [Shortlist and pruning proof](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L199) · [Ledger checks](../qfn_zero_ulp_mtp_draft_diet_experiments.py#L89)

| Draft head | B/block and weights/block | Rows | B/row | Total B | TP2 B/rank |
|---|---|---:|---:|---:|---:|
| Profile Q8_0 | 34 / 32 | 248,320 | 2,720 | 675,430,400 | 337,715,200 |
| Silicon Q6_K | 210 / 256 | 248,320 | 2,100 | 521,472,000 | 260,736,000 |
| Q6_K 64K | 210 / 256 | 65,536 | 2,100 | 137,625,600 | 68,812,800 |
| Q6_K 32K | 210 / 256 | 32,768 | 2,100 | 68,812,800 | 34,406,400 |
| Q6_K 16K | 210 / 256 | 16,384 | 2,100 | 34,406,400 | 17,203,200 |
| Q6_K 1K | 210 / 256 | 1,024 | 2,100 | 2,150,400 | 1,075,200 |
| Full Q4_0 | 18 / 32 | 248,320 | 1,440 | 357,580,800 | 178,790,400 |
| Full Q2_0 | 18 / 64 | 248,320 | 720 | 178,790,400 | 89,395,200 |

At fixed row format the head ratio is exactly $V/V_s$, or $485/64=7.578125$ for 32K. With prompt augmentation, $V_s$ counts the distinct union, including required special tokens. Every extra Q6_K row costs 2,100 B on its owner. The TP2 fifteen-hop sums are **3,911,040,000 B** for the head and **1,481,902,080 B** for the block. [Head format proof](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L184) · [Row-ratio proof](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L199)

### The required acceptance retention

Let $E$ be mean committed tokens and $T$ mean elapsed time per transaction on the same workload. With positive denominators, $E'/T'>E/T$ iff $E'/E>T'/T$, equivalently $(E-E')/E<(T-T')/T$. At constant conditional acceptance $p$, one guaranteed emission and the surviving draft hops give $E(p,D)=\sum_{j=0}^D p^j=(1-p^{D+1})/(1-p)$ for $0\le p<1$. At $p=1$, the limit is $D+1$. With depth-dependent conditional acceptance use $1+\sum_{j=1}^D\prod_{i=1}^j p_i$, or measure $E$ directly. A pooled per-hop acceptance percentage alone cannot reconstruct that sum. [Geometric chain](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L213) · [Throughput threshold](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L224) · [Fractional loss budget](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L229)

The table holds fixed all costs outside the draft block and head. It scales each of those two component times by its own per-rank byte ratio. The RTX anchors are 4.521 and 3.585 ms. On MI50 the measured UD-IQ1_S f7 time is **16.223 ms at 281.8 tok/s**, rounded here to 16.22 ms. We price seven Q6_K hops at the separately reported 180.3 µs/hop. The MI50 block estimate assumes 723 GB/s, the measured head throughput, giving $7\times71,201,792/723,000,000=0.68937$ ms. The MI50 fixed term is 14.26853 ms. A measured MI50 block duration can replace that assumption directly. [MI50 head measurement](qfn_empirical_trained_qfn_mi50_audit.md#L306) · [MI50 f7 measurement](qfn_empirical_trained_qfn_mi50_audit.md#L852) · [Exact rational sweep](../qfn_zero_ulp_mtp_draft_diet_experiments.py#L122)

| Draft change | f15 ms | f15 retention threshold | f15 tok/s | f7 ms | f7 retention threshold | f7 tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 24.220 | 100.000% | 200.63 | 16.220 | 100.000% | 256.54 |
| Q8_0, top-6 | 23.841 | 98.435% | 203.82 | 16.169 | 99.688% | 257.35 |
| Q8_0, top-4 | 23.651 | 97.653% | 205.45 | 16.144 | 99.532% | 257.75 |
| Q4_0, top-10 | 22.682 | 93.648% | 214.24 | 15.935 | 98.245% | 261.13 |
| Q4_0, top-6 | 22.481 | 92.820% | 216.15 | 15.908 | 98.079% | 261.57 |
| Q4_0, top-4 | 22.381 | 92.406% | 217.12 | 15.895 | 97.997% | 261.79 |
| Q6_K 64K | 20.892 | 86.260% | 232.59 | 15.291 | 94.272% | 272.13 |
| Q6_K 32K | 20.296 | 83.797% | 239.42 | 15.124 | 93.246% | 275.13 |
| Q6_K 16K | 19.997 | 82.565% | 243.00 | 15.041 | 92.732% | 276.65 |
| Q6_K 1K, half coverage | 19.718 | 81.411% | **84.53** | 14.963 | 92.251% | **111.31** |
| Full Q4_0 head | 22.799 | 94.133% | 213.13 | 15.823 | 97.555% | 262.97 |
| Full Q2_0 head | 21.249 | 87.734% | 228.68 | 15.391 | 94.887% | 270.37 |
| Q4_0 top-4 block + Q6_K 32K head | **18.456** | **76.202%** | **263.29** | **14.800** | **91.243%** | **281.17** |

These scenario rates use $p=0.80$ throughout except the 1K witness, which uses $p'=0.40$. Exact break-even uses a strict inequality. For the combined case the two time ratios are $431800351051/566649061300$ and $51895380661/56876241000$. The modeled gains at constant acceptance are **62.66** and **24.62 tok/s**. The published f7 rate reflects the benchmark's actual emissions. Cold bytes, per-shard imbalance, gather locality, low-bit unpacking and graph launches all affect how much of a projected time saving reaches the critical path.

## C. When a suffix lookup pays

The dispatch probes once per hop. A hit proposes its recorded successor, a miss runs the neural predictor. If the hit probability is $h$, lookup costs $c_s$ and a neural call costs $c_n$, then $c_{hyb}=c_s+(1-h)c_n$. The strict saving condition is $c_s<hc_n$. Conditional hit and miss precisions give $p_{hyb}=hp_s+(1-h)p_n$. Here $p_n$ describes misses. Measuring precision for a switch on a *hit* requires the neural counterfactual on those same hits. With 40% hits, a 10 µs lookup and the RTX average of 540.4 µs/neural hop, expected draft time is **334.24 µs/hop**. [Dispatch](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L243) · [Expected cost](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L248) · [Conditional acceptance](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L252) · [Strict savings](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L255)

For an alternative hop with otherwise equal expected reward $R$ and time $V$, the old rate is $\lambda=(R+p_n)/(V+c_n)$. Choosing suffix strictly improves the rate iff $p_s-p_n>-\lambda(c_n-c_s)$. Use incremental costs at the decision point, cancelling probe time already sunk on both branches. At $R=1$, $V=10$ ms, replacing a 0.50 ms, 80%-precision call by a 0.01 ms, 78%-precision lookup raises throughput from **171.43 to 177.82 tok/s**. A deep-chain switch that changes downstream survival must price the complete difference in expected emissions. [Switch theorem](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L259) · [Lower-precision win](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L266)

For $m$ free substitutions out of $D$, the time moves from $V+Dc_n$ to $V+(D-m)c_n$. At equal emission the exact rate multiplier is their ratio. With five free hits in f15, time falls to **21.518 ms**, a **1.12557×** speedup. If acceptance changes, multiply this factor by $E'/E$. “Zero-compute” means zero neural projection on the hit. Lookup, host/device handoff and predictor-state repair each have an elapsed cost. [Chain-level speedup](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L270)

## D. Three ways a draft optimization can fail

1. **Coverage.** Suppose a formerly correct proposal survives exactly when its winner belongs to the shortlist. Define $c_v=P(\text{covered}\mid\text{formerly correct})$. Then $p'=p c_v$, and for positive depth any strict coverage loss lowers the chain expectation. New winners that become correct after shortlisting require a separate gain term. At $p=0.80$, $c_v=0.50$, $D=15$, the exact expectations are $148292923329/30517578125$ and $50862608363/30517578125$. That is **4.859263 → 1.666666**, a **65.701% loss**, despite a **242.5×** head reduction. In the actual 64-row profile, raw ID ranges 64K/32K/16K/1K contain the recorded winner on 61/60/55/32 rows. Adding the fixture prompt's one extra ID gives 63/62/57/34. These observations count target ID coverage on one prompt. The conditional coverage of a deployed draft requires paired proposal data. [Coverage law](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L302) · [Collapse](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L315) · [End-to-end loss](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L324)
2. **Ambiguous suffixes.** In the sequence of pairs $(1,3),(1,4),(1,4),(1,4),(1,4)$ an earliest-occurrence lookup with $L_{min}=1$ proposes 3. Under the empirical continuation law it succeeds one time in five. At $V=16.11$ ms and one hop, the free suffix earns $1.2/16.11$ against $1.8/16.61$ for the neural call, **74.49 vs 108.37 tok/s**. The exact loss criterion is $V(p_n-p_s)>c_n(1+p_s)-c_s(1+p_n)$. Match length, continuation ambiguity and verifier cost jointly determine the decision. [Suffix trap](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L331) · [One-symbol witness](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L337)
3. **Missing proposal support.** If $q_v=0<p_v$, the rejection branch must carry at least $p_v$ in aggregate, hence $\alpha\le 1-p_v$. Erasing that coordinate from the residual leaves total emitted mass $1-p_v<1$. For $p=(1/2,1/3,1/6)$ and $q=(3/4,1/4,0)$, $\alpha=3/4$. The last token carries **2/3 of the conditional residual**. Dropping it leaves mass **5/6**. Even renormalizing the resulting emission gives $(3/5,2/5,0)$. [Missing-support bound](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L340) · [Erased residual mass](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L349)

## Replay results and evidence limits

The Python target follows the 64 observed top-two ID/logit pairs on the recorded greedy path. The JSON supplies rounded decimals. To make the full-row comparison reproducible, the fixture fills every other coordinate with a prefix-dependent lower score and shifts IDs deterministically off-path. Serial rows use exact rational nearest-even binary32 encoding. The verifier uses native binary32 packing. A seeded 12-expert, 32-coordinate dot-product fixture perturbs the two candidate scores, rounds Q8 weights to a signed Q4 grid for the diet and selects ten or four routes. The online suffix automaton indexes the fixture prompt and committed tokens. An exhaustive small-alphabet comparison checks its longest-suffix and earliest-successor behavior against direct search. [Fixture and encoder](../qfn_zero_ulp_mtp_draft_diet_experiments.py#L256) · [Suffix oracle](../qfn_zero_ulp_mtp_draft_diet_experiments.py#L234)

| Greedy proposal, depth 15 | Transactions for 64 IDs | Accepted drafts | Corrections | Bonus rows | Differing IDs / binary32 words |
|---|---:|---:|---:|---:|---:|
| Baseline neural | 15 | 49 | 13 | 2 | 0 / 0 |
| 32K plus prompt-active | 16 | 48 | 14 | 2 | 0 / 0 |
| Q4 / top-4 | 20 | 44 | 19 | 1 | 0 / 0 |
| Suffix first | 16 | 48 | 14 | 2 | 0 / 0 |

Each run compares **15,892,480 words**. The hybrid dispatch had 11 lookup hits and 208 neural calls across provisional hops, including discarded suffixes. Depths 0, 1, 7, 15 and adaptive depth exercise empty proposals, early mismatch and full acceptance. These are completed fixture rows. Reproducing the original device's native logits requires the weights, backend and full logit dumps. The audit itself documents a verifier arithmetic change with 0/64 ID differences and a substantial logit discrepancy. [Greedy replay](../qfn_zero_ulp_mtp_draft_diet_experiments.py#L342) · [Hardware word-parity incident](qfn_empirical_trained_qfn_mi50_audit.md#L694)

For stochastic replay, the suite builds a finite rational target law using the recorded top-one mass and an explicit split of the remainder. At each nonbonus step it enumerates the complete joint law of draft ID and emitted ID, checking both marginals exactly. A forward sampler exercises rejection and full-support correction for 64 emissions. A second sampler shares a serial target draw and draws the proposal conditionally from the same joint law. All four policies give **0 differing coupled IDs**, and their committed fixture rows also compare word-for-word. This coupling demonstrates path equality under shared outcomes. Forward runs exercise the distributional guarantee with independently consumed randomness. [Joint kernel](../qfn_zero_ulp_mtp_draft_diet_experiments.py#L420) · [Stochastic replay](../qfn_zero_ulp_mtp_draft_diet_experiments.py#L451)

## Integration in Llaminar/llaminar

1. **Bind separate target and predictor owners.** In `Qwen4ExpPredictorGraph`, attach a proposal policy at the recursive Dense0 draft invocation. Keep the exact trunk, target routing, target norm and target head on the verifier path. The policy returns a global token ID and, for stochastic verification, access to its actual normalized proposal law at that prefix. Tag cached draft state by request, committed position and predictor configuration. [Predictor graph](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/models/qwen4exp/Qwen4ExpPredictorGraph.cpp#L99-L117) · [Predictor cache and layer identity](qfn_kv_cache_moonshots.md#L28)
2. **Repack the predictor once at load.** At the prepared-weight role selection, identify the 19 Q8_0 matrices in source block 48. Build draft-owned Q4_0 buffers and bind the existing F32/BF16 operands with their actual prepared pitches. If testing IQ4_XS, account for 136 B per 256 weights, source-row alignment (640 is not divisible by 256), shard cuts and kernel support. Route the predictor's own top-$k'$ slots with a defined tie rule and weight normalization. Record the original expert IDs. Peak startup VRAM includes any co-resident source and repack buffers. [Prepared representation selection](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/loaders/PreparedWeightRepresentationContract.h#L203-L216) · [IQ4_XS block layout](qfn_gdn_undo_spec_and_weight_entropy.md#L147)
3. **Select draft rows before projection in `LMHeadStage`.** Construct a deduplicated union of offline frequent IDs, prompt-active IDs and required special IDs. Intersect it with each rank's vocabulary ownership. Keep aligned packed rows, bias and a compact-to-global ID map together. Project the draft's final-normalized M=1 activation on those rows. Merge local records with the global-ID tie rule. For a compressed full head, bind a draft-only packed view. A post-GEMM mask still reads the full matrix. The verifier's M=16 path needs its complete native projection contract. [LMHeadStage row selection](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/compute_stages/stages/LMHeadStage.cpp#L208-L258) · [Sharded vocabulary ownership](qfn_moe_prefetch_sampling_and_serving.md#L125)
4. **Probe the committed suffix index before launching neural work.** Build an index over prompt token IDs, extend it after commit, and advance a transaction-local cursor over provisional IDs. On a sufficiently precise match, propose its known continuation. The Python reference keeps the earliest end position in each suffix-automaton state and follows suffix links when the occurrence has no successor. On a miss, use the neural predictor if its KV and input-mix state describe the exact proposed prefix. After skipped neural hops, either end the suffix burst for verification or reconstruct the needed predictor state before resuming. Charge that reconstruction to the hybrid. Discard provisional cursors after a mismatch. [Suffix implementation](../qfn_zero_ulp_mtp_draft_diet_experiments.py#L173) · [Transactional commit and rollback](qfn_canonical_dag_and_transactional_mtp.md#L75)
5. **Verify and measure at the transaction boundary.** Compare exact target rows on the same logical prefixes with serial M=1, preserving cache visibility, arithmetic and tie handling. Commit the accepted IDs plus the correction or bonus once, with identical EOS/budget clipping. For stochastic mode, represent absent draft IDs with zero probability and retain every positive target residual across ranks. Benchmark paired prompts with fixed hardware, clocks, mix and depth. Record committed tokens, depth-wise survival, suffix hit precision and counterfactual neural precision, local rows read, state-repair time, PeerPush and wall time. Use total emitted tokens divided by total wall time to decide whether the measured configuration passes the threshold. [Residual implementation](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/src/v2/execution/mtp/MTPRejectionSampler.cpp#L433-L495) · [Target-word and throughput contracts](../MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean#L65)

## Reproduction

From the repository root, the following checks run the complete deterministic suite, count the 28 public theorems and check both documentation linters on the module via stdin.

```bash
export PATH="$HOME/.elan/bin:$PATH"
module=MLResearch/QFNZeroULPMTPDraftDietAndSuffix.lean
python3 -B -Werror qfn_zero_ulp_mtp_draft_diet_experiments.py
grep -c '^theorem ' "$module"
lake env lean --trust=0 -DwarningAsError=true "$module"
{ cat "$module"; printf '\n#lint only docBlame\n#lint only docBlameThm\n'; } \
  | lake env lean --trust=0 -DwarningAsError=true --stdin -
```
