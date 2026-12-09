# Track 63 · Expert-union reuse, GPU residency and bookend specialization

An eight-token decode window dispatches 80 routed slots per layer and visits **40.1715 distinct experts** on average. At sixteen tokens the corresponding counts are 160 and **64.5156**. A scheduler that loads each visited expert block once can reduce weight reads by **1.99146× at MTP f7** and **2.48002× at f15** while preserving each token's original FP32 accumulation order. Pooling the 48 layers, **77.0668%** of decode dispatches land in their layer’s 50 most-used experts. Window unions size the grouped work. Hit mass determines the expected service cost per dispatch. [Machine-readable capture](./qfn_live_numerical_profile_q4kxl.json) · [Audit §9.3](./qfn_empirical_trained_qfn_mi50_audit.md#L763)

The data come from an unsplit CPU FP32 reference execution of UD-Q4_K_XL over 595 prefill tokens and 63 greedy one-token decode steps. The windows slide over recorded tokens. Actual speculative verification can visit different routes. The silicon measurement in §8.5 comes from a separate two-RTX-3090 f15 run using UD-IQ1_S. The Python suite loads the JSON directly and uses separate, explicitly constructed traces for the scheduling tests. [Capture protocol](./qfn_empirical_trained_qfn_mi50_audit.md#L702) · [Verification suite](../qfn_moe_hotset_bookend_experiments.py)

## Window unions and the uniform reference

Let $E_t$ be the $k$ distinct experts selected at token $t$, $U_t=\bigcup_{j=1}^t E_j$ and $J_t$ the Jaccard similarity of $E_t$ and $E_{t-1}$. Each new expert is first charged exactly once. For a pair with intersection size $i$, the union has size $2k-i$, so the successive novelty is $d(J_t)=k(1-J_t)/(1+J_t)=k-i$. Subtracting the whole prefix can only reduce novelty. Thus

$$
 |U_M|= k+\sum_{t=2}^M |E_t\setminus U_{t-1}|
 \;\le\; k+\sum_{t=2}^M d(J_t).
$$

Equality on the right holds for pairs. Later returns to an expert absent from the immediately preceding token can make the inequality strict. [Prefix identity](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L32) · [Diminishing marginal](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L44) · [Pair identity](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L49) · [Chain bound](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L69)

| Tokens | PF mean (p50 / p90) | DEC mean (p50 / p90) | Uniform mean | DEC / uniform | PF read reuse | DEC read reuse |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 16.2854 (16 / 20) | 16.2218 (16 / 20) | 19.8047 | 0.8191 | 1.2281× | 1.2329× |
| 4 | 26.5922 (27 / 34) | 25.3684 (25 / 32) | 38.8433 | 0.6531 | 1.5042× | 1.5768× |
| 8 · f7 | 43.0626 (43 / 57) | 40.1715 (39 / 52) | 74.7397 | 0.5375 | 1.8578× | **1.9915×** |
| 16 · f15 | 67.2942 (67 / 91) | 64.5156 (62 / 86) | 138.5693 | 0.4656 | 2.3776× | **2.4800×** |
| 32 | 98.4427 (98 / 133) | 97.0573 (92 / 130) | 239.6357 | 0.4050 | 3.2506× | 3.2970× |
| 63 | 133.0607 (133 / 174) | 128.8542 (122 / 158.3) | 364.2265 | 0.3538 | 4.7347× | **4.8892×** |

For $N$ tokens, each layer contributes $W=N-M+1$ windows. The suite inverts the six-significant-digit per-layer means only after checking that the rounding interval times $W$ contains exactly one integer. It sums those integers over the 48 layers and checks the independently published pooled means and uniform ratios. For decode at $M=8,16,63$ the exact means are $107981/2688$, $4129/64$ and $6185/48$. Read reuse is the ratio of total independent fetches to total grouped fetches, $kM/\overline{|U|}$. An average of individual window ratios weights the windows differently. [Traffic identity](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L127) · [Exact rational witnesses](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L145)

Adjacent Jaccard has mean 0.262060 PF and 0.261789 DEC, with median 0.250 and p90 $7/13$ in both phases. Substituting the mean into $d$ gives a **lower** bound on mean pair novelty by convexity. For the chain check, the two-token union totals give the exact sum of novelties. Edge $t$, between tokens $t-1$ and $t$ in zero-based indexing, occurs in $w_t=\min(t,W,M-1,N-t)$ windows. Each novelty lies in $[0,k]$. Assigning the available total to the largest $w_t$ first gives a rigorous upper bound over every ordering consistent with the summary. The suite checks all 48 layers at each width, also capping by the layer's observed support. At $M=8$ the resulting mean caps are 54.4469 PF and 58.1109 DEC. The profile omits the pair sequence needed for the exact path-specific right-hand side. The suite additionally exhausts all length-one through length-three traces of a small top-two router and checks both sides on every trace. [Profile, package B](./qfn_live_numerical_profile_q4kxl.json)

For a pool of $E$ experts and independent tokens with per-token inclusion probabilities $q_i$, linearity of expectation gives $F_M(q)=\sum_i[1-(1-q_i)^M]$. Dependence between slots within one token is allowed. Strict convexity of $x^M$ on nonnegative reals for $M\ge2$ gives $F_M(q)\le E[1-(1-\bar q)^M]$, strictly for nonconstant marginals. The proof also establishes Schur concavity by Jensen on each row of a doubly stochastic mixing matrix and summing its columns. For one draw, $\bar q=1/E$. For QFN top-ten sampling, $\sum_i q_i=10$ and $\bar q=10/512$. At $M=1$ all choices with the same total inclusion have the same expected union. Temporal correlation falls outside the independence hypothesis. All 576 captured layer/phase/width means fall below their independent uniform references in a separate empirical check. [Strict Jensen and mixing theorem](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L83)

## Capacity, dispatch service and replacement

| Layer statistic | PF | DEC |
|---|---:|---:|
| Mean Gini (min–max) | 0.811769 (0.661649–0.917512) | 0.875923 (0.754334–0.927251) |
| Mean untouched out of 512 | 236.354 (46.16%) | 383.146 (74.83%) |
| Top-10 dispatch mass, mean (max) | 30.0249% (53.8824%) | 33.3598% (43.3333%) |
| Top-50 dispatch mass, mean (max) | 65.2745% (87.7647%) | 77.0668% (92.0635%) |
| Mean of layer max/mean load | 29.6999× | 29.3926× |

Let $p_i$ be a fraction of dispatches, so $\sum_i p_i=1$ and $q_i=k p_i$ for fixed-width distinct slots. With equal expert sizes and constant service prices $g$ on GPU and $b>g$ on CPU, a capacity-$C$ set $S$ maximizes hit mass $H=\sum_{i\in S}p_i$ exactly when every resident is at least as frequent as every nonresident. A single exchange of $i$ for $j$ changes hit mass by $p_j-p_i$. Equal counts allow deterministic lower-ID tie breaking. The expected serial dispatch cost is $T(H)=g+(1-H)(b-g)$. The cold and uniform-placement speedups are $b/T(H)$ and $T(C/E)/T(H)$, respectively. Uniform placement averages service cost over uniformly chosen size-$C$ sets. [Exchange optimality in both directions](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L151) · [Dispatch expectation](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L171) · [Speedup ratios](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L198)

The following is a **normalized service simulation** with $g=1$ and $b=4$. The JSON publishes distributions of per-layer top-10 and top-50 mass, without layer-labeled values or expert-ID histograms. Equal layer sizes let us recover the exact pooled integer counts at these two anchors. For decode they are 10,088 and 23,305 dispatches out of 30,240. At other capacities we use the lower chord of the mean sorted rank-mass curve through ranks 0, 10, 50 and $D$, where $D$ is the largest observed support (363 PF, 211 DEC). Each segment has constant modeled per-rank mass. Concavity gives the capture bounds, with upper limits from the neighboring segment slopes. The displayed interval endpoints are rounded. [Capacity calibration](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L206) · [Machine-readable skew summaries](./qfn_live_numerical_profile_q4kxl.json)

| Phase | GPU slots | Compatible mean hit mass bounds | Modeled hit mass | Service | Cold / scheduled | Uniform / scheduled |
|---|---:|---:|---:|---:|---:|---:|
| PF | 32 | 49.41–63.28% | 49.41% | 2.5176 | 1.589× | 1.514× |
| PF | 50 | 65.27% | 65.27% | 2.0418 | 1.959× | 1.816× |
| PF | 64 | 66.83–77.61% | 66.83% | 1.9952 | 2.005× | 1.817× |
| DEC | 32 | 57.40–74.50% | 57.40% | 2.2780 | 1.756× | 1.674× |
| DEC | 50 | 77.07% | 77.07% | 1.6880 | **2.370×** | **2.196×** |
| DEC | 64 | 79.06–92.36% | 79.06% | 1.6282 | 2.457× | 2.226× |

Layer-specific Gini and dead counts further constrain missing rank masses. For example, L0 has Gini 0.661649 and 149 dead experts in PF, then 0.754334 and 301 untouched in DEC. For L23 the two pairs are (0.848616, 240) and (0.913728, 411). The suite’s `--layers` output includes all 96 rows and per-layer service-speedup intervals. To derive them, write the decreasing rank probabilities $p_j$ as a mixture of uniform prefixes with mixture weights $j(p_j-p_{j+1})$. The prefix length $J$ has mean $E(1-G)$ under the population Gini convention, and $H(C)=\mathbb E[\min(1,C/J)]$. A lower bound on this expectation at mean $z$ is $1-z/(4C)$ for $z\le2C$ and $C/z$ for $z\ge2C$, the convex minorant obtained by joining the tangent at $2C$. For a support of size $D_l>C$ a concave majorant is $\min(1,1-(z-C)/D_l)$. The suite allows for Gini rounding, at least one dispatch per live rank, and at most one dispatch per expert per token. It checks the published top-10/top-50 means and quantiles against the layer enclosures. Recovering actual IDs or measuring cross-phase hit rates requires the original route histogram or trace. [Per-layer inputs](./qfn_live_numerical_profile_q4kxl.json)

For a grouped window the serial cost is $g|U|+(b-g)|U\setminus S|$. Averaging this identity works for arbitrary correlated windows. Under independent tokens the mean distinct miss count is $\sum_{i\notin S}[1-(1-q_i)^M]$. On live traffic, multiplying the observed mean union by $1-H$ would conflate slot frequency with distinct-window frequency. Profile-guided **window** placement should count windows containing each expert when the objective is missed weight fetches. A disjoint phase shift can send static hit mass to zero. Capacity-$C$ LRU incurs at most one miss per distinct expert in a phase supported on at most $C$ IDs, for arbitrary initial history. After the latest reference to a phase ID, at most $C-1$ other phase IDs can become more recent. The guarantee requires a fitting phase working set. [Window cost and expectation](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L181) · [Static shift](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L216) · [LRU recovery](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L264)

## Exact grouping and the measured DRAM floor

Keep each router-selected ID, gate, token index and **original route slot**. Bucket work by expert. For each bucket, reuse the weight block across its input rows, compute exactly the reference per-slot value and scatter it to its unique address. Then reduce slots $0,\ldots,k-1$ with the original FP32 step and initial accumulator. The proof uses equality of the entire scattered buffer under permutation and requires no associativity of addition. It instantiates the final accumulator with 32-bit words. The suite checks 500 binary32 output words across all six widths using separately rounded multiply and add in multi-output dot products. All 500 agree bit for bit. Reordering the slots themselves can turn zero into one on the inputs $2^{24},1,-2^{24}$. [Scatter lookup](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L277) · [Permutation](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L287) · [Expert-first replay](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L294) · [FP32 order witness](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L308)

At a fixed dispatch count $kM$, a one-fetch-per-expert kernel has modeled time $a+c|U|=a+ckM/R$, with fixed overhead $a$ and per-expert fetch cost $c$. Greater reuse lowers baseline DRAM time. A change saving $d$ per fetched block saves $d|U|$, so the ratio of additive gains is the ratio of the two union sizes. A common fractional reduction applied to 158 and 204 µs/L yields a gain ratio of $79/102=0.7745$. Pure fixed-overhead savings obey a different law. Physical DRAM transactions, tile reloads, cache hits, link overlap and clock effects require measurement. [Baseline monotonicity](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L315) · [Per-fetch savings](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L322) · [Hardware calibration](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L332)

On two RTX 3090s, the f15 run recorded **7.586 ms/transaction for 48-layer GV_HCFFN**, or **158.0 µs/L** on moderately skewed traffic, against **204 µs/L** in the uniform synthetic benchmark. The reported 10–15 µs/L microbench improvements realized 0.135 and 0.159 ms/transaction end to end. The lower live fetch baseline explains the direction of compression. Predicting the end-to-end delta also requires the fraction of service time the kernel change removes and measurements of the other transaction stages. [Hardware audit §8.5](./qfn_empirical_trained_qfn_mi50_audit.md#L688)

## Bookend precision and the L47 skip boundary

Let $r=\|S\|/\|V\|$ for the post-gate shared output $S$ and the routed output $V$. The following uses per-layer token medians. Body cosine and sigmoid are the means of the 46 layer medians. Here $\sigma(g)$ denotes a sigmoid gate value.

| Layers | PF / DEC norm ratio | PF / DEC shared sigmoid | PF / DEC shared–routed cosine |
|---|---:|---:|---:|
| L0 | 1.72226 / 1.91433 | 0.3730 / 0.4091 | +0.153 / +0.176 |
| L1–L46, median of ratios | 0.34774 / 0.34894 | 0.1458 / 0.1409 | +0.061 / +0.060 |
| L47 | 3.27123 / 3.09072 | 0.3067 / 0.3079 | +0.342 / +0.326 |

Every body layer has median $r<1$ in both phases. The respective body ranges are 0.191–0.802 and 0.251–0.848. The often-quoted body reference of about 0.350 PF / 0.357 DEC is close to the **all-layer pooled token medians** in the file, 0.350426 / 0.356493. The body-only median of layer medians is given above. Before the shared gate L47 has median norm ratios of 10.594 / 10.3909. At the six sampled interior layers (3, 8, 15, 23, 31, 40), mean pairwise routed-expert cosine spans 0.0143–0.0426 across phases. Their median weighted-sum norm divided by the sum of weighted norms spans 0.376–0.461, compared with 0.691/0.692 at L0 and 0.481/0.506 at L47. [Shared and routed summaries and sampled reconstruction](./qfn_live_numerical_profile_q4kxl.json)

For angle cosine $c$, normalized squared output norm is $D^2=1+r^2+2rc$, where $D=\|S+V\|/\|V\|$. At nonzero output, fractional perturbations bounded by $\epsilon$ have component condition numbers $r/D$ (shared) and $1/D$ (routed). Their ratio is **exactly $r$**. If $c\ge-\rho$ with $0\le\rho<1$, then $D\ge1-\rho$. This gives the conservative shared-error cap $\epsilon r/(1-\rho)$ and routed cap $\epsilon/(1-\rho)$. Here $\rho$ bounds destructive alignment and can be zero for a verified nonnegative cosine. Using the audit's rounded PF reference gives $1.72/0.35=4.91$ at L0 and $3.27/0.35=9.34$ at L47 for the **shared-to-routed sensitivity ratio relative to body**. Absolute cross-layer output errors also depend on $D$, perturbation size and subsequent layers. [Energy identity](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L343) · [Norm floor](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L356) · [Perturbation bounds](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L367) · [Exact condition-number ratio](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L386) · [Bookend calibration](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L390)

| QSA layer | PF gate < 0.05 (%) | DEC gate < 0.05 (%) | PF gate > 0.9 (%) |
|---|---:|---:|---:|
| L03 | 2.1248 | 0.8743 | 0.00000 |
| L07 | 1.8587 | 0.7973 | 0.00005 |
| L11 | 0.3368 | 0.1387 | 0.00011 |
| L15 | 0.0997 | 0.0375 | 0.00003 |
| L19 | 0.2664 | 0.0754 | 0.00003 |
| L23 | 1.0746 | 0.7234 | 0.00952 |
| L27 | 0.1358 | 0.1139 | 0.00014 |
| L31 | 0.0880 | 0.0189 | 0.00000 |
| L35 | 0.1783 | 0.0651 | 0.00000 |
| L39 | 2.6385 | 0.8329 | 0.00167 |
| L43 | 0.0112 | 0.0016 | 0.00000 |
| **L47** | **24.7477** | **24.5802** | **0.27089** |

Each PF fraction covers 3,655,680 scalar gates per layer ($595\times24\times256$). All interior upper-tail percentages round to 0.0% at the audit's precision, including small positive values. The JSON supplies upper-tail fractions for PF. Whole-head eligibility would require a joint per-head gate test. For the eight sampled layers, median **excess kurtosis** of routed post-SwiGLU activations at L47 falls to 1.97768 PF / 1.91362 DEC. The six sampled interior layers span 10.7881–21.1623. Including L0 extends the nonterminal range to 39.0872. L47 is closer to Gaussian than the heavy-tailed layers on this statistic. A Gaussian has excess kurtosis zero. [QSA and SwiGLU measurements](./qfn_live_numerical_profile_q4kxl.json)

A skipped gated scalar or uniformly gated vector has local absolute error $\|gy\|\le\tau\|y\|$ for $0\le g<\tau$. For a componentwise mask the squared errors sum in Euclidean norm over the skipped coordinates, giving the same cap relative to their input norm. Subsequent projection and router decisions need their own error budget. At $g=1/32<0.05$, $y=1$, binary32 retains **0x3d000000** and skipping emits **0x00000000**. This counterexample makes gate skipping a lossy, opt-in, KLD-gated experiment. [Gate norm bound](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L398) · [Binary32 witness](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean#L405)

## Integration in Llaminar

1. **Feed the hybrid planner layer-specific counts.** `MoERoutedExpertPlacementPlanner` already orders histogram counts, breaks ties by lower ID and caps tiers by count and bytes. A documented CUDA hybrid topology held 32 or 34 of 512 experts per layer on GPU. Use the observed byte budget, rank within each layer and log requested IDs, hits and CPU fallbacks on held-out PF and DEC. For `ExpertOverlay`, log distinct missed IDs per window, promotions, evictions, transfer bytes and wait time. If block sizes or device service costs vary, rank by measured benefit under the actual byte constraint. [Planner and topology evidence](./qfn_moe_prefetch_sampling_and_serving.md#L118)
2. **Batch the f7/f15 verifier at a layer boundary.** Build descriptors after final routing, keyed by (layer, expert), carrying (token, slot, gate). Keep the shared branch available on its own schedule. Dispatch hot groups on the resident device and collect cold groups through the CPU/overlay path. Scatter into disjoint slot buffers, synchronize both devices, then run the canonical token fold. Keep speculative row identity and acceptance/rollback intact. Record union sizes, bytes actually read and device critical-path time alongside the logical reuse ratio.
3. **Test bit equality at the arithmetic boundary.** Match dequantization, input conversion, accumulation order, FMA contract, gate multiplication and fragment shape at every output lane. Compare slot buffers, combined outputs, router IDs and logits bitwise against the reference on both bookends and body layers. Run held-out prompt, phase-shift and cache-capacity sweeps on the target hardware. The §8.5 router cascade gave max KL 0.155 after a one-ULP arithmetic change despite zero greedy-token differences. [Silicon and parity evidence](./qfn_empirical_trained_qfn_mi50_audit.md#L688)
4. **Keep both shared bookends in the precision budget.** Evaluate any change in shared precision separately on L0 and L47. For an explicitly enabled L47 gate-skip experiment, collect per-head mask coherence and saved work, propagate the observed post-projection error, and compare held-out mean/max KLD, logit differences and route flips against predeclared acceptance limits. Whole-head execution savings and acceptable downstream loss require those measurements.

## Reproduce

From the repository root, these commands use cached dependencies, check all 28 public theorems, and replay the deterministic suite. Lean 4.34.1 reads the lint source from standard input with `--stdin -`. The lint runs on the declarations in that input module.

```bash
export PATH="$HOME/.elan/bin:$PATH"
f=MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean
lake env lean --trust=0 -DwarningAsError=true "$f"
{ cat "$f"; echo '#lint only docBlame'; } | lake env lean --trust=0 -DwarningAsError=true --stdin -
grep -c '^theorem ' "$f"
python3 -B -Werror qfn_moe_hotset_bookend_experiments.py
```

Add `--layers` to the Python command to inspect the individual Gini values, dead fractions, hit-mass enclosures, service-speedup ranges and shared/routed ratios. [Lean module](../MLResearch/QFNMoEHotSetCachingAndBookendSchedule.lean) · [Python suite](../qfn_moe_hotset_bookend_experiments.py)
