# Track 66 · Online ExpertOverlay caching under domain shifts

**Decision — HOLD-FOR-HYBRID GO.** At capacity 128, a prose-prefill residency map captures 50.10% of held-out decode slots. Refreshing it from the request's own prefill raises that to 67.41%. The separate filtered-window evaluation reports 68.4–71.0% hit and 1.90–1.96× net speedup at a 4× CPU penalty. These numbers support a bounded hybrid trial. Request-level latency, including prefill uploads, is the deployment criterion. [Batch 20 validation archive](qfn_batch20_outofsample_validation.json) · [Audit §10.3](qfn_empirical_trained_qfn_mi50_audit.md#L878) · [Track 66 motivation in §10.6](qfn_empirical_trained_qfn_mi50_audit.md#L924)

## What transferred from prose to code and mathematics?

The Q4_K_XL capture has 512 experts per layer, 48 layers and ten routed slots per token. The source is prompt595 ML prose. The held-out request combines a C++20 lock-free SPSC ring buffer with SPD Krylov/Lanczos mathematics. Its unsplit CPU FP32 reference supplies 554 prefill tokens (PF) and 31 decode steps (DEC). Each entry below is a percentage of routed slots. The first four hit columns fit and evaluate on the same phase. The two OOS columns fix the prompt595 **PF** resident set before observing held-out routes. [Capture metadata and Track 63B per-capacity records](qfn_batch20_outofsample_validation.json)

| Capacity | 48L weights (GB) | p595 PF | HO PF | p595 DEC | HO DEC | OOS PF | OOS DEC | Pooled base → HO DEC | PF-prime 8 → HO DEC | PF-prime 16 → HO DEC |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 2.41 | 38.52 | 32.52 | 51.88 | 48.74 | 4.58 | 10.71 | 18.64 | 24.85 | 28.81 |
| 32 | 4.81 | 53.69 | 48.65 | 72.77 | 67.43 | 8.11 | 18.46 | 27.64 | 31.63 | 39.54 |
| 50 | 7.52 | 65.27 | 60.51 | 85.77 | 79.66 | 11.51 | 25.40 | 35.24 | 38.21 | 45.93 |
| 64 | 9.63 | 72.10 | 67.23 | 91.92 | 86.34 | 14.01 | 31.02 | 41.01 | 43.38 | 50.56 |
| 128 | 19.26 | 90.26 | 84.63 | 99.69 | 99.09 | 25.10 | 50.10 | 60.68 | 60.83 | 67.41 |
| 192 | 28.88 | 97.10 | 92.80 | 100.00 | 100.00 | 36.54 | 62.04 | 75.92 | 72.00 | 77.78 |

The columns come from `track63b_cross_prompt_residency_and_rescues.by_C`, using the uniform-capacity `oos_u_p5pf_to_*`, `pool_u_to_hodec` and `rescue_b3_k*_u_hodec` fields. The verifier reads the archive as exact decimal rationals and cross-checks held-out in-sample metrics against `track63_rocm_l47_kld_and_track62_heldout_router` wherever that block has a row (16 through 128). Each pooled or primed column is a separate policy evaluation. Adding their gains would double-count some routed slots. [Archive](qfn_batch20_outofsample_validation.json) · [Verification suite](../qfn_online_expert_overlay_caching_experiments.py)

At C=50, 128 and 192 the exact k=16 increases are 20.5309, 17.3118 and 15.7392 percentage points. The audit quotes +15.8 pp at C=192 from the displayed 77.8% and 62.0%. The archive also records 768 copies over 48 layers for each of these priming runs, totaling 2,406.9 MB and an estimated 100.29 ms on PCIe4. Available prefill overlap and subsequent request length determine how much of that cost reaches the critical path. [Archive](qfn_batch20_outofsample_validation.json) · [Audit](qfn_empirical_trained_qfn_mi50_audit.md#L878)

### Set overlap and hit mass

For equal nonempty capacity-$C$ sets, write $I=|S\cap T|$ and $J=I/(2C-I)$. Solving gives $I=2CJ/(1+J)$. For a normalized nonnegative target routing law $q$, write $H_q(A)=\sum_{e\in A}q_e$. The identity and bound
$H_q(S)=H_q(S\cap T)+H_q(S\setminus T)\le H_q(S\cap T)+1-H_q(T)$
explain why the weight of the shared IDs matters. A disjoint source set under a target-supported law hits zero, while the target hits one and attains the optimum over feasible sets. [Intersection inversion](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L25) · [Mass decomposition](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L38) · [Tail bound](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L43) · [Disjoint optimum](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L98)

Fix one $C$-set and draw the other uniformly without replacement from $E$ experts. Each source ID occurs in $\binom{E-1}{C-1}$ target sets, so $\mathbb E[I]=C^2/E$. The ratio $\mathbb E[I]/\mathbb E[2C-I]=C/(2E-C)$ equals $50/974=0.051335$ at C=50. Averaging Jaccard itself gives **0.051801**, computed from the exact hypergeometric distribution. Both are close to the archived PF Jaccard **0.059**. The inversion holds per pair of sets. Applying it to a rounded cross-layer mean cannot recover an exact intersection count for any particular layer. [Inclusion count](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L55) · [Uniform expected overlap](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L65) · [Ratio of means](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L89)

## Which migrations earn back their cost?

The audit reports that 50–60% of distinct active IDs in an f7/f15 window occur only once. At C=50 the broader archived window summary gives 20.4–42.7 naive LRU migrations per layer per transaction. The audit describes roughly 1.3 GB/tx of traffic and narrows the f15 result to 38–43 migrations for 38–42% hit and 1.06–1.11× net at R=4. The separate warm595→HO token-DEC replay gives 23.65 ms/token of modeled PCIe4 stall at C=50, 13.36 ms at C=128 (78.69% hit), and 9.50 ms at C=192 (84.85% hit). Token-DEC stalls and f15 hit rates use different work units. [Audit table](qfn_empirical_trained_qfn_mi50_audit.md#L878) · [Archived LRU and CUDA summaries](qfn_batch20_outofsample_validation.json)

| C | Static OOS f15 hit | Filtered k=8 f7/f15 hit | Filtered copies/L/tx | Net R=4 | Net R=10 |
|---:|---:|---:|---:|---:|---:|
| 50 | 22.5–23.2% | 38–46% | 3.9–6.4 | 1.36–1.42× | — |
| 128 | 47.6–48.3% | 68.4–71.0% | 5.6–7.1 | 1.90–1.96× | — |
| 192 | 60.9–62.0% | 79.5–81.7% | 3.8–5.9 | 2.28–2.39× | 3.51–3.78× |

The hit and net ranges at C=128 and 192 appear under `cuda_track62_audit_and_track63_65_silicon_summaries.track63_cuda_live_speculative_2x3090.rescue_2hit_lfu_k8_oos_C128_192`. The audit supplies the filtered migration ranges, the C=50 filtered row, and the **6–11×** migration reduction. The JSON's broader C=50 static window summary is 22.5–25.2%. It omits the paired per-window migration records needed for an exact hardware ratio. At C=50 the rounded marginal ranges give an envelope from $38/6.4=5.9375$ to $43/3.9\approx11.026$. The suite checks both sources. A dash marks an unreported net speedup. [Archive](qfn_batch20_outofsample_validation.json) · [Audit](qfn_empirical_trained_qfn_mi50_audit.md#L878)

### First loads, eviction bursts and metadata

Take a cohort of initially absent, previously unseen IDs. Scan the stream and charge an upload when the prior-use count crosses a threshold. With $n_1$ singleton IDs and $n_2$ recurring IDs, eager first-touch uploads total $n_1+n_2$ and second-touch uploads total $n_2$, including zero singleton uploads. Equal-size experts therefore save exactly $n_1/(n_1+n_2)$ of first-load bytes. If singleton IDs make up 50–60% **of this cold cohort**, that is 50–60% of its traffic. The audit's fraction uses all active IDs. Resident singletons, historical sightings, unequal byte sizes and repeated evictions affect the byte savings on a real stream. [Eager first loads](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L133) · [Second-touch loads](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L150) · [Traffic fraction](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L159)

A full LRU orders the stack by last use. After a burst of at least $C$ distinct cold IDs with no intervening hot access, its top $C$ excludes every old hot ID. Reloading them can push total LRU traffic above the first-load count. For an episode of $r$ uses with immediate promotion at threshold and retention thereafter, the extra CPU misses are $\min(r,2)-\min(r,1)=\mathbf1_{r\ge2}$. Batched scoring, budget contention or a delayed copy can cost additional misses. A cap of $k$ permits at most $\min(k,n_2)$ uploads from the cold recurring cohort. [LRU burst](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L174) · [Cold-miss premium](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L190) · [Budgeted savings](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L194)

One implementation stores a two-bit saturating count of distinct windows per expert, resetting at a prompt boundary. Existing per-transaction route multiplicities supply `rc`. Visit each active ID once per completed window, update its packed count, then test `rc >= 2` or `seen_windows >= 2`. A singleton with a prior sighting can qualify. The packed history takes exactly $512\times2/8=128$ bytes per layer, or 6,144 bytes across 48 layers. EWMA scores, route counts, directories, weights and staging space have separate budgets. [Packed filter](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L198)

## Recovery time and word equality

Under $s_{t+1}=\gamma s_t+c_t$ with $0<\gamma<1$, an old expert starting at $S\ge0$ and receiving no hits has score $\gamma^t S$. A new expert starting at zero and receiving $c>0$ counts every window reaches $c(1-\gamma^t)/(1-\gamma)$. Set $q=c/(c+(1-\gamma)S)$ and $z=\log(q)/\log(\gamma)$. The first tie-or-better window is $\lceil z\rceil$, since $\gamma^t\le q$. A strictly better score first occurs at $\lfloor z\rfloor+1$, including when $z$ is an integer. [Stale mass](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L210) · [Rising mass](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L216) · [Power criterion](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L224) · [Both integer thresholds](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L231)

With no decay the catch-up time is $\lceil S/c\rceil$. For $S=80,c=3$, the verifier finds 27 windows for plain LFU and 4, 8 and 16 for $\gamma=1/2,3/4,15/16$, respectively. Once a feasible PF target is fixed, let $d=|S_{pf}\setminus S_{base}|$. A work-conserving shadow with $k>0$ completed copies per window leaves $\max(0,d-kw)$ pending after $w$ windows. Exactly $\lceil d/k\rceil$ windows suffice. Contention, headroom and simultaneous target changes can extend wall time. [Plain LFU](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L252) · [Shadow completion](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L266)

A conditional phase-regret bound follows. Suppose every missing hot expert satisfies the new-count lower bound, every replaceable stale expert satisfies the old-score upper bound, and no other candidate displaces a hot expert. If all hot experts become eligible by window $a$, the target can be filled by $W=\max(a,\lfloor z\rfloor+1)+\lceil d/k\rceil$ under the preceding publication assumptions. With at most $N$ routed slots per window, a horizon of $L$ windows, and at most $d$ uploads (only target IDs are promoted), excess serial service time over an initially warm target is at most $N\min(L,W)(b-g)+d\,c_{mig}$ for $b\ge g$. This conservative corollary charges every early slot as an extra miss. An adversary changing the target before warmup can defeat recovery in every phase.

The residency theorem permits an arbitrary word type and an arbitrary ordered fold, including rounded addition. Give each slot its expert, inputs, quantized weights and routing weight. If CPU and GPU return identical per-slot words, any change of placement preserves the entire folded word. Vectors of output words can serve as the word type. Arithmetic reassociation, input recasting or differing contraction modes break the premise. The archive's live CUDA run observed zero token diffs across 213 speculative transactions and 10,224 layer evaluations. That is distinct evidence from the model's per-word comparison. [Ordered-word invariance](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L281) · [Live CUDA summary](qfn_batch20_outofsample_validation.json)

## Latency, bandwidth and reuse

Measure $g$ and $b$ as GPU and CPU service time per routed slot. Let $H$ be the fraction of slots hitting, $m$ the uploads per slot and $c_{mig}$ the exposed time per upload in a serial accounting. Then $T=Hg+(1-H)b+m\,c_{mig}=g+(1-H)(b-g)+m\,c_{mig}$. Dynamic residency beats static precisely when $m\,c_{mig}<(H_{dyn}-H_{stat})(b-g)$. A filter with fewer hits than LRU still wins if $(H_{LRU}-H_f)(b-g)<(m_{LRU}-m_f)c_{mig}$. When the two paths overlap copies differently, use their **difference in exposed time** on the right. Divide copies/L/tx by slots/L/tx before combining them with per-slot costs. [Net latency](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L298) · [Static break-even](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L302) · [Filtered versus LRU](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L307)

On one copy channel with independently available compute time $A$, exposed time per window is $\max(0,k\,t_{pcie}-A)$. Zero stall requires $k\,t_{pcie}\le A$. For $b>g$, $\lceil c_{mig}/(b-g)\rceil$ reuses recover the upload cost. Strict profit takes $\lfloor c_{mig}/(b-g)\rfloor+1$. When $b-g\le c_{mig}$ a single future use can at best tie. With $b\le g$ there is no positive per-reuse saving to amortize a positive transfer cost. [Async roofline](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L312) · [Reuse boundary](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L339)

The serial speedup relative to CPU-only expert service is $b/T$. Normalizing $g=1$, $R=b/g$ and exposed stall per slot $a$, it becomes $R/[1+(1-H)(R-1)+a]$. The static columns below use archived OOS DEC hits and zero migration. The filtered columns give the **zero-stall ceiling** at each hit endpoint. Compare them with the reported net ranges above. At C=192, R=10, the reported range approaches the ceiling to publication precision. Marginal hit and speed ranges cannot identify a unique migration time across runs. [Normalized ratio](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L317) · [Exact capacity calibrations](../MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean#L327)

| C | Static R=4 | Static R=10 | Filtered R=4 ceiling | Filtered R=10 ceiling |
|---:|---:|---:|---:|---:|
| 50 | 1.2354× | 1.2964× | 1.399–1.527× | 1.520–1.706× |
| 128 | 1.6019× | 1.8212× | 2.053–2.139× | 2.601–2.770× |
| 192 | 1.8701× | 2.2641× | 2.477–2.582× | 3.515–3.778× |

## Deterministic replay of a phase shift

All four policies start with the same source-heavy multi-domain base, fitted on 32 prior source windows and two prior target windows. Each sees 16 source transactions, one held-out PF transaction and 32 held-out DEC transactions. A transaction contains 16 tokens × 10 distinct slots per token. Each phase has 20 core IDs, with four shared between phases, plus 12 rotating recurring IDs drawn from a domain-specific ring and 40 singletons. Exactly 40/72 (55.56%) of unique IDs are one-hit wonders per window. Training and PF use only preceding observations. This constructed trace exercises the policy mechanics independently of the archived QFN captures. [Trace, policies and assertions](../qfn_online_expert_overlay_caching_experiments.py)

LRU updates on every slot. Plain LFU keeps cumulative counts and publishes its global top 50 after each window. The filtered policy uses $\gamma=1/2$, up to 16 PF promotions and up to eight strict score-improving swaps after each DEC transaction. It stages copies before publishing the next directory. All misses execute on the CPU. A copy costs six GPU-slot time units. Shadow policies have 24 units of independent overlap per transaction and synchronous LRU has zero. All uploads, including those after the last measured transaction, are charged.

| Policy | DEC hits / 5,120 | DEC copies | Exposed time | Net R=4 | Net R=10 | Differing output bits |
|---|---:|---:|---:|---:|---:|---:|
| Static | 512 | 0 | 0 | 1.0811× | 1.0989× | 0 |
| Unfiltered LRU | 3,552 | 1,568 | 9,408 | 1.0649× | 1.7877× | 0 |
| Plain LFU | 2,168 | 16 | 60 | 1.4591× | 1.6127× | 0 |
| Filtered EWMA-LFU + PF shadow | 2,976 | 256 | 768 | 1.6623× | 2.0330× | 0 |

LRU buys 576 more hits than the filter, but exposes 8,640 more transfer-time units. At R=4 those hits save only 1,728 units of computation. The copy ratio is **1,568/256 = 49/8 = 6.125×**. Including all held-out PF work and the 16 priming uploads, filtered speedups are 1.6266× and 1.9766×. As a sensitivity check, advancing the recurring ring by six positions per window instead of eight gives **1,472/250 = 5.888×**. A 6–11× benefit is workload-dependent even with identical capacity, budgets and singleton share.

The reference evaluates each tiny GEMV using row-major host weights. The overlay copies weights into a column-major layout and dispatches hits through a separate loop. Both round products and additions to binary32, then reduce by original slot order. The verifier XORs actual and reference FP32 output words and counts differing bits on every token in all three phases. Reversing the order of the same weighted contributions in a control changes the output. This exercises the theorem's hypotheses in software. Real backend validation needs matching quantization, dequantization, rounding, contraction and reduction on the actual kernels.

## Llaminar integration

1. **Seed the base per layer.** In `DeviceMoERebalancePolicyShared`, fit the static base from representative domains. Use request PF counts for the shadow target. Record startup footprint separately from transient staging. The 19.26 GB at C=128 and 28.88 GB at C=192 are 48-layer expert-weight totals. Provision model buffers and RCU overlap separately.
2. **Bound each copy queue.** Try PF budgets of 8 and 16 and steady-state budgets of 4 and 8 per layer per transaction. Maintain packed per-epoch sightings and a separate EWMA score array. Rank eligible nonresidents against the lowest-scoring replaceable residents with deterministic ID tie-breaking. Require a strict improvement. Reduce the upload budget when pending bytes exceed measured overlap on the shared link.
3. **Publish by generation.** In `ExpertOverlayRCU`, retain each transaction's original mapping, copy weights into shadow slots, wait for the completion fence, then publish the new directory. Reclaim old slots after the last reader completes. Scatter CPU and GPU results into original routed slots and use the existing canonical reduction.
4. **Decide on request-level measurements.** On the proposed 2×CUDA+2×CPU and 2×ROCm+2×CPU paths, compare static, eager LRU, plain LFU and the combined policy on the same accepted and rejected drafts. Record per-layer hits, unique IDs and singletons, actual bytes, queue wait, exposed PCIe time, PF-inclusive latency and raw output-word diffs. The archive covers two prompt domains and a separate live CUDA grouping probe. End-to-end hybrid throughput and device word parity need a paired deployment run.

## Reproduce

From the repository root, these commands check the module, its documentation and the deterministic stdlib-only suite. The module has seven public theorems in each of its four sections.

```bash
export PATH="$HOME/.elan/bin:$PATH"
lake env lean --trust=0 -DwarningAsError=true MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean
{ cat MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean; echo '#lint only docBlame'; } |
  lake env lean --trust=0 -DwarningAsError=true --stdin -
grep -c '^theorem ' MLResearch/QFNOnlineExpertOverlayCachingAndShift.lean
python3 -B -Werror qfn_online_expert_overlay_caching_experiments.py
```
