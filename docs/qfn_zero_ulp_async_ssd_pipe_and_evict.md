# Batch 25 · Track 81 · Overlapping QFN drafting and verification at 0 ULP

Across 256 greedy emissions, asynchronous drafting, pipeline rollback and MoE-aware tree verification each reproduced the serial target’s IDs, logit words and recurrent-state words. In the calibrated cost model, SSD peaked at **1.058560× with 12 cached outcomes**. Filling all five spare verifier rows with low-probability branches that introduced cold experts reduced throughput from **62.500000 to 50.931677 tokens/s**. The equivalence results come from Lean and a binary32 fixture. The timings are projections using two recorded QFN profiles. [Experiment](../qfn_zero_ulp_async_ssd_pipe_evict_experiments.py)

## Execution boundary at `qfn-megakernels@64d4245054`

The 2026-12-10 graph builder puts one complete transaction inside the device-controlled loop. The runner orders draft hops 1…D, groups the condition and D proposal rows for verification, then publishes accepted state and the correction or bonus that conditions the next draft. An SSD cache must therefore belong to one request, checkpoint and in-flight chain. Within that scope, the accepted length and published token identify the resumed prefix. [Graph predicate and selector, lines 113–141](https://github.com/llaminar/llaminar/blob/64d4245054/src/v2/execution/mtp/DeviceGenerationGraphProgram.cpp#L113-L141) · [Draft loop](https://github.com/llaminar/llaminar/blob/64d4245054/src/v2/execution/runner/OrchestrationRunnerMTP.cpp#L2886) · [Grouped verifier](https://github.com/llaminar/llaminar/blob/64d4245054/src/v2/execution/runner/OrchestrationRunnerMTP.cpp#L3444) · [Accepted-state publication](https://github.com/llaminar/llaminar/blob/64d4245054/src/v2/execution/runner/OrchestrationRunnerMTP.cpp#L5175-L5190)

The live CPU Q4_K_XL capture routes 10 of 512 experts. For M = 1, 2, 4, 8, 16, the mean distinct decode experts per layer are **10, 16.2218, 25.3684, 40.1715, 64.5156**. M=1 follows from top‑10. The other four values come from `package_b_moe_router_experts_lmhead.router_decode.window_unique_experts[M].mean`. The script interpolates linearly between knots. The separate held-out profile supplies the tier_0 hit fraction h from `track63b_cross_prompt_residency_and_rescues.by_C[C].oos_u_p5pf_to_hodec.hit_rate`, with the hot set selected on prompt595 prefill and evaluated on held-out decode. Using h for newly exposed experts is a modeling assumption. [Live union measurements](qfn_live_numerical_profile_q4kxl.json) · [Cross-prompt residency](qfn_batch20_outofsample_validation.json)

## SSD / Saguaro

While the target verifies, a helper drafts continuations for distinct outcomes (k, bonus). A hit reuses the associated continuation. A miss drafts from the exact committed prefix. Both pass through the same greedy target verifier. Saguaro explicitly covers multiple verification outcomes. PEARL overlaps drafting and verification with adaptive length, and Mirror-SD uses early-exit signals for rollouts across heterogeneous devices. [Kumar, Dao & May, SSD / Saguaro, March 2026](https://arxiv.org/abs/2603.03251) · [Liu et al., PEARL, ICLR 2025](https://arxiv.org/abs/2408.11850) · [Bhendawade et al., Mirror-SD, 2025](https://arxiv.org/abs/2510.13161) · [Hit](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L46) · [Miss](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L50) · [Target-word equivalence](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L55)

For F equal-cost slots, sorting the joint masses gives the attainable maximum $H(F)=\sum_{i=1}^F p_{(i)}$. Under constant hop acceptance $a$, length weights are $w_k=(1-a)a^k$ for $k<D$ and $w_D=a^D$. Lean also proves the reciprocal-miss case of Saguaro’s continuous allocation law. For miss cost $1/f_k$, allocating $f_k=B\sqrt{w_k}/\sum_j\sqrt{w_j}$ minimizes weighted misses at total budget B. Before the cap, consecutive allocations have ratio $\sqrt a$. The integer sweep ranks individual outcomes directly. [Top-F optimality](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L67) · [Capped geometric shape](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L89) · [Budget and global minimum](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L104)

The sweep uses D=7, a=0.75 and four conditional token probabilities (0.55, 0.25, 0.14, 0.06) per length. With C=64, $V=18000+200U_8[1+7(1-h)]$ µs, where $U_8=40.1715$ is the mean union size. One helper processes F alternatives at 5,250 µs each. Serial costs $V+5250$ and overlap costs $\max(V,5250F)+(1-H(F))5250$. With shared-GPU contention the verifier takes $1.12V$. Since $0.12V>5250$, even perfect hits lose to serial on this saturated device. A CPU, idle PP stage or helper GPU supplies the independent bandwidth assumed by the helper curve. [Expected step time](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L131) · [Contention threshold](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L248) · [Perfect-hit obstruction](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L253)

| F | H(F) | Helper time, µs | Helper speedup | Same-GPU speedup |
|---:|---:|---:|---:|---:|
| 1 | 0.137500 | 69,356.002 | 1.010408× | 0.908505× |
| 6 | 0.511893 | 67,390.441 | 1.039879× | 0.932261× |
| 12 | 0.738430 | 66,201.119 | 1.058560× | 0.947248× |
| 13 | 0.764797 | 69,484.814 | 1.008535× | 0.949024× |
| 16 | 0.835295 | 84,864.702 | 0.825760× | 0.825760× |

## Pipeline parallelism at B=1

In the two-stage split, stage 0 owns L0–L23 and can prepare next-token roots while the last stage runs L24–L47 and the MTP block `blk.48`. The upstream changes cover stage membership, an early conditional NextToken send, stationary sharded GPU stages, capacity-aware splits and direct PeerPush broadcast. SPD pipelines tokens within one target. PipeSpec studies hierarchical model stages and rollback. Track 81 speculates only on stage 0. [PPStage.cpp](https://github.com/llaminar/llaminar/blob/64d4245054/src/v2/collective/PPStage.cpp) · [NextToken send](https://github.com/llaminar/llaminar/commit/9965c802ce) · [GPU-stage admission](https://github.com/llaminar/llaminar/commit/f8aed37e73) · [Split pricing](https://github.com/llaminar/llaminar/commit/4a84043d32) · [PeerPush](https://github.com/llaminar/llaminar/commit/ac91789d50) · [SPD, May 2026](https://arxiv.org/abs/2605.30852) · [PipeSpec, Findings of ACL 2025](https://aclanthology.org/2025.findings-acl.669/)

For balanced stages of duration $T_s=V/P$, one serial traversal uses P of $P^2$ stage slots. The idle fraction is $(P-1)/P$. K root jobs fit on stage 0 if $K T_{root}\le(P-1)T_s$. At equality stage 0 has zero bubble during that interval. One matching root saves one stage on the next traversal. All candidate images start from the same local checkpoint. Publication selects the resolved image or recomputes from that checkpoint. The other stages retain their own committed state. [Bubble](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L140) · [Two and four stages](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L145) · [K-root capacity](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L149) · [Stage-0 saturation](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L156) · [Root lookup](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L161) · [Rollback-safe publication](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L168)

The curves set $T_{root}=T_s$, $K=P-1$ and charge $c_{rb}=900+100K$ µs **per attempt**, including bookkeeping and expected rollback. Speedup is $V/(V+c_{rb}-p_{hit}T_s)$. Strict gain requires $p_{hit}>c_{rb}/T_s$. Equality ties, and a lower hit probability loses. [Break-even](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L177) · [No-gain region](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L259) · [Loss and tie](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L264)

| P / K | Serial bubble | Break-even hit fraction | p=0.05 | p=0.25 | p=0.50 | p=0.75 | p=1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 / 1 | 50% | 0.030851 | 1.009667× | 1.123059× | 1.306463× | 1.561462× | 1.940145× |
| 4 / 3 | 75% | 0.074042 | 0.994025× | 1.046014× | 1.119181× | 1.203354× | 1.301218× |

## EVICT and free bucket-slack tree filling

EVICT truncates the draft before target verification. The QFN adaptation prices an added row by $\Delta C=c_{base}+c_{exp}\Delta|U_t|+c_{miss}\Delta|U_t\setminus tier_0|$. The units are µs per transaction, with expert coefficients applied to mean per-layer counts. The scenario sets $c_{base}=100$, $c_{exp}=200$ and $c_{miss}=200(S-1)$ for cold/hot service ratio S. Keep hop t while its unconditional reach probability $0.84^t$ satisfies $P(acc_t)/\Delta C\ge\lambda^*$, using an incumbent $\lambda^*=4/64000$ tokens/µs. Stopping at the first failure maximizes prefix surplus when the marginal surplus crosses zero once. [EVICT, May 2026](https://arxiv.org/abs/2605.00342) · [Distinct and cold set increments](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L189) · [Marginal ratio](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L200) · [Cutoff optimality condition](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L205)

| Tier_0 slots/layer C | OOS h | Depth at 4× | Depth at 8× | Depth at 10× | M / spare rows at 8× |
|---:|---:|---:|---:|---:|---:|
| 16 | 0.107056 | 11 | 6 | 4 | 8 / 1 |
| 32 | 0.184610 | 11 | 6 | 5 | 8 / 1 |
| 50 | 0.254032 | 11 | 8 | 5 | 16 / 7 |
| 64 | 0.310215 | 12 | 8 | 6 | 16 / 7 |
| 128 | 0.501008 | 13 | 9 | 8 | 16 / 6 |
| 192 | 0.620363 | 13 | 11 | 10 | 16 / 4 |

At C=64 and S=8 the eighth and ninth hops each cost 3,647.237 µs. Their reach probabilities are 0.247876 and 0.208216, straddling the price of 0.227952 expected tokens. Stopping at d=8 leaves seven slots in M=16 after accounting for the condition row. `BoundedLogicalBucket` rounds B=1 logical widths to powers of two, including M=4, 8 and 16. Padded rows are inert. Using them requires explicit live tree nodes, parent-specific attention and recurrent state, and publication along the accepted path. `MTPPrefixTreeSelector.h` provides a Top-B selector with zero production callers at the pinned revision. [Width policy](https://github.com/llaminar/llaminar/blob/64d4245054/src/v2/execution/mtp/MTPVerifierPhysicalWidthPolicy.h#L10-L17) · [Width calculation and padding contract](https://github.com/llaminar/llaminar/blob/64d4245054/src/v2/execution/mtp/MTPVerifierPolicy.h#L64-L92) · [Prefix selector](https://github.com/llaminar/llaminar/blob/64d4245054/src/v2/execution/mtp/MTPPrefixTreeSelector.h#L63) · [Selector and unit-test commit](https://github.com/llaminar/llaminar/commit/385b738fdf) · [Slot bound](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L214)

Each spare slot can host a candidate from previously verified logits or a matching suffix with **zero neural draft calls**. The recycling table stores two uint32 successor IDs for each of 248,320 vocabulary IDs in **1,986,560 bytes**. The alternative suffix fixture scans 256 committed IDs, at most 1,024 bytes of ID payload, for matches of up to eight tokens. Lookup and incremental verifier work still consume time. For a feasible branch at incumbent rate $E/T$, strict gain is equivalent to $\Delta E_{branch}>(E/T)\Delta C_{branch}$. Recompute cost against the union of all already selected nodes. [Token Recycling, ACL 2025](https://arxiv.org/abs/2408.08696) · [SuffixDecoding, NeurIPS 2025 Spotlight](https://arxiv.org/abs/2411.04975) · [Table footprint](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L218) · [Strict fill condition](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L221) · [Verified tree words](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L234)

| M=16, d=10, initial 62.5 tok/s | Extra expected tokens | New experts | New cold experts | Added µs | Result, tok/s |
|---|---:|---:|---:|---:|---:|
| Reuse existing union | 0.02 | 0 | 0 | 100 | 62.714509 |
| Two new tier_0 experts | 0.12 | 2 | 0 | 500 | 63.875969 |
| C=64 OOS expectation | 0.12 | 2 | 1.37957 | 2,431.398 | 62.018866 |
| Two new tier_1 experts | 0.02 | 2 | 2 | 3,300 | 59.732541 |
| All five slots, disjoint cold additions | 0.10 | 10 | 10 | 16,500 | 50.931677 |

**Static TRAIN mis-selection.** The pinned greedy ROCm table charges 33,853 µs at d=1, 64,089 at d=7, 72,849 at d=8 and 104,359 at d=15. Its d=7→8 cliff is **8,760 µs**. Its guard selects exact logical rows on TP4/PP1. For $E_d=\sum_{i=0}^d0.9^i$, the static maximum over all 15 depths is d=7 at 88.865919 tok/s. Anchoring d=1 at TRAIN and adding $1400(1-h)(U_{d+1}-U_2)$ µs of incremental cold exposure flips the C=64 optimum to **d=5, 66.337563 tok/s**. Following d=7 yields **65.300512 tok/s** on the same overlay curve. The comparison prices whole TRAIN transactions independently of the bucket-launch model. [Cold-slack counterexample](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L271) · [TRAIN table and admission](https://github.com/llaminar/llaminar/blob/64d4245054/src/v2/execution/mtp/MTPDepthCostProfile.h#L33-L84) · [Cliff](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L277) · [Ranking reversal](../MLResearch/QFNZeroULPAsyncSSDPipeAndEVICT.lean#L288)

## Binary32 replay

The seeded four-layer target rounds its recurrent operations to binary32 in a fixed order. Each run compares all 256 emitted IDs, 8,192 packed logit words and 1,024 packed state words against independent serial scheduling. PP pre-executes candidate stage images before the last stage produces its token. Tree verification evaluates every live node from its parent checkpoint before following the greedy path. The dirty control deliberately lets a rejected image overwrite stage 0 on a miss. [Replay harness](../qfn_zero_ulp_async_ssd_pipe_evict_experiments.py)

| Schedule | Exercised paths | Different IDs | Different logit words | Different state words |
|---|---|---:|---:|---:|
| SSD, F=6 | 47 hits, 29 fallbacks | 0 | 0 | 0 |
| PP2 | 205 hits, 50 rollbacks | 0 | 0 | 0 |
| PP4 | 226 hits, 29 rollbacks | 0 | 0 | 0 |
| PP2 dirty | 42 misses | 227 | 8,160 | 1,020 |
| PP4 dirty | 29 misses | 129 | 7,659 | 926 |
| EVICT chain | 76 truncations in 80 transactions | 0 | 0 | 0 |
| EVICT + recycling | 28 side rows verified, 4 accepted, 77 transactions | 0 | 0 | 0 |
| EVICT + suffix | 13 side rows verified, 1 accepted, 79 transactions | 0 | 0 | 0 |

The profiles calibrate the economic model. Acceptance, device overlap, route estimates for individual branches and replay logits are synthetic. Run both checks from the repository root. The Python output includes every SSD fan-out from 1 through 16.

```sh
lake build --wfail MLResearch.QFNZeroULPAsyncSSDPipeAndEVICT
python3 -B -Werror qfn_zero_ulp_async_ssd_pipe_evict_experiments.py
```
