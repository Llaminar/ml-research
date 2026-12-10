# Track 78 · Draft-seeded, accept-prefix 0-ULP verifier LMHead screening

On Track 70's 4,096-row fixture, a greedy f15 verifier that **rejected its first draft** fetched **13 distinct native rows**, on both Q8_0 and Q6_K. Unordered greedy screening fetched **192 and 189**, respectively. When all 15 drafts accepted, the verifier used the bonus position and fetched all 192 or 189 rows. Across both banks, both f7 windows, every first-mismatch index, and TP2 and TP4, exhaustive native replay and screened verification agreed on every accepted count, emitted ID and binary32 score word. These are controlled packed-weight experiments. The live QFN capture supplies the calibration statistics. [Verification suite](../qfn_zero_ulp_verifier_lmhead_early_stop_experiments.py) · [Track 70](qfn_startup_lmhead_shadow_screen.md)

## What the live QFN data establish

The CPU FP32 `UD-Q4_K_XL` capture has a Q8_0 head, 248,320 vocabulary rows and hidden width 2,560. Its 64 LMHead records cover the last position of a 595-token prefill and 63 decode steps. The suite checks step identity, both winning IDs, each exported top-two difference and hidden norm, the FINAL_NORM-to-head equality check, static row-norm quantiles, and the separate prefill/decode cohorts. The packed fixture uses the exported norm quantiles and FINAL_NORM hot channels. [Profile](qfn_live_numerical_profile_q4kxl.json) · [Profile checks](../qfn_zero_ulp_verifier_lmhead_early_stop_experiments.py#L24)

| Quantity | Min | p10 | p50 | p90 | Max |
|---|---:|---:|---:|---:|---:|
| Top-1 logit, 64 steps | 13.44460 | 19.83550 | 22.58480 | 31.21108 | 35.25280 |
| Top-1/2 margin, 64 steps | 0.09704 | 0.39906 | 2.65895 | 14.30547 | 19.92640 |
| Hidden L2, 64 steps | 97.34010 | 126.12380 | 159.68800 | 188.56450 | 204.02000 |
| Static LMHead row L2, entire vocabulary | 0.316929 | 0.554379 | 0.659176 | 0.773621 | 1.41416 |

The **63 decode** medians are 22.5898 for the winning logit, 2.68653 for the margin, and 89.5218% for top-1 probability mass. Package A's prefill median hidden L2 is 149.274 and its decode median is 159.671. The profile exports static row-norm summaries and individual prediction records. Estimating a trained verifier survivor union would also require the row-aligned shadow endpoints, draft IDs and verifier activations. In particular, 89.5218% is target probability mass on the winning ID. The proposal agreement rate is a separate quantity. A different, dual-RTX-3090 Q6_K f15 trace assigns 4.647 ms of a 24.22 ms step to the head at 98.8% of peak bandwidth. [Capture and trace](qfn_startup_lmhead_shadow_screen.md#L7)

## The cutoff and the emitted prefix

At startup, decode the actual prepared native row $w_i$ and its packed Q4_0 shadow $q_i$. Store the **least outward binary16** $r_i$ whose square covers $\sum_j(w_{ij}-q_{ij})^2$. The suite checks integer squares and the preceding half word. For exact input $h$, the real-dot error is at most $r_i\lVert h\rVert_2$. If the shadow uses a quantized activation $h'$, add $\lVert q_i\rVert_2\lVert h-h'\rVert_2$. Include the native and shadow arithmetic error budgets and round endpoints outward so that $\ell_{t,i}\le z_t[i]\le u_{t,i}$ holds for the **deployed native score**. In the dyadic fixture an integer square root with ceiling gives the outward width. The independently accumulated binary32 reference lies inside every one of the 131,072 tested intervals. [Track 70 enclosure](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L24) · [Native rounding](../MLResearch/QFNStartupLMHeadCertifiedShadowScreen.lean#L38) · [Packed radius](../qfn_zero_ulp_verifier_lmhead_early_stop_experiments.py#L65)

For a reached draft position, read the exact native word at $d_t$ first. A competing row is certified **DefOut** if $u_{t,i}<z_t[d_t]$, or if the two are equal and $d_t<i$. Keep $S_t=\{d_t\}\cup\{i\ne d_t:\neg\mathrm{DefOut}(i,d_t)\}$. An accepted draft starts at the global optimum. If all other rows are DefOut, $S_t=\{d_t\}$ and one native read suffices. When intervals overlap, every surviving challenger in this fixed-cut implementation receives native replay. Ranking uses descending numeric score and ascending global ID. The result carries the winning row's original word, preserving the sign of zero. The exhaustive winner always survives. Maximizing over the survivors therefore returns the same correction when the draft loses. [Canonical order](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L35) · [Draft exclusion](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L42) · [Winner retention](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L49) · [One-read theorem](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L57) · [Refinement equivalence](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L71) · [Replay and word identity](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L88) · [Accepted incumbent](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L96)

Let $g_t$ be the exhaustive native winner and $D$ the number of proposals. The first mismatch is
$$
a=\min\bigl(\{t<D:g_t\ne d_t\}\cup\{D\}\bigr).
$$
Return the IDs $d_0,\dots,d_{a-1},g_a$ paired with their native words. Changing every result strictly after $a$ leaves the accepted count and this entire list identical. Thus a verifier can stop native execution immediately after the **completed** correction. If $a=D$, the terminal word is the bonus. The formalization uses an absent list entry at $D$ as the sentinel and proves invariance for *any* completion of an omitted suffix. [First mismatch](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L116) · [Emitted words](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L124) · [Causal non-interference](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L134)

## Native rows and weight traffic

Track 70's Q4_0 greedy screen used a native shadow-center seed **per position** and swept the shadow **per vocabulary row**. Its greedy Q8_0 fixture fetched 12/4,096 rows per position (0.293%), 96 in either f7 window and 192/4,096 (4.688%) at f15. Its top-10 f15 count was 211/4,096 (5.151%) for Q8_0 and 206 for Q6_K. The published 1.8720× → 1.7192× and 1.4480× → 1.3569× single-position to f15 comparisons price **top-10**. The table below uses the appropriate greedy comparator for the verifier and reproduces top-10 as a separate control. [Track 70 Q8_0 counts](qfn_startup_lmhead_shadow_screen.md#L95) · [Q6_K counts and pricing](qfn_startup_lmhead_shadow_screen.md#L108)

| Unordered reference | f7 first / second union | f15 union | Dense/screened at f7, first / second | Dense/screened at f15 |
|---|---:|---:|---:|---:|
| Q8_0 greedy | 96 / 96 | 192 | 1.80641× / 1.80641× | 1.73304× |
| Q6_K greedy | 95 / 94 | 189 | 1.40873× / 1.40921× | 1.36461× |
| Q8_0 top-10 | 111 / 113 | 211 | 1.79454× / 1.79297× | 1.71922× |
| Q6_K top-10 | 111 / 109 | 206 | 1.40102× / 1.40198× | 1.35693× |

With $U_a=\bigcup_{t=0}^a S_t$, ideal weight traffic per tile is
$$
B_{\rm ver}(a)=V(b_s+b_m)+\#U_a\, b_{\rm nat}.
$$
For the **same seed and cutoff rule** at all positions, $U_a\subseteq U_D$ and $B_{\rm full}-B_{\rm ver}(a)=(\#U_D-\#U_a)b_{\rm nat}$. The inequality is strict for positive native width if any skipped position introduces a new ID. Across different seeding rules the two full unions can differ. A weak rejected draft can leave extra survivors. Subsequent activations reuse decoded weights or retained packed bytes, and each still needs its own dot. When reuse fails, charge actual misses, up to $\sum_{t=0}^a\#S_t$ row reads with within-position reuse. [Union contraction](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L153) · [Strictness](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L162) · [Byte ledgers](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L198) · [Exact saving](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L204) · [Incremental cache misses](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L212)

At QFN width, Q4_0 costs $80\times18=1,440$ B/row and the half radius adds 2 B/row, for **358,077,440 B per shadow sweep**. Q8_0 costs $80\times34=2,720$ B/row and Q6_K costs $10\times210=2,100$ B/row. A dense tile with ideal weight reuse costs 675,430,400 B or 521,472,000 B respectively. With $K$ distinct fixture rows out of 4,096, the exact projected total is $358{,}077{,}440 + (248{,}320/4{,}096)K b_{\rm nat}$. The exact dense/screened ratio is $b_{\rm nat}/(1{,}442+K b_{\rm nat}/4{,}096)$. Fractions scale the fixture's rate to production dimensions. The numerator charges one dense weight sweep for the whole tile. [Width and residency ledger](qfn_startup_lmhead_shadow_screen.md#L120)

### Controlled f7 and f15 transactions

Both banks have $V=4,096$, width 256 and 16 queries from the Track 70 deterministic fixture. The shadow is rebuilt against each packed bank. Fixture medians for winner/gap are 22.5886/2.6981 for Q8_0 and 22.5972/2.6586 for Q6_K. For a controlled rejection, the proposal at $a$ is the native runner-up. All other proposals equal the native winner. Only the test harness sees that oracle. The verifier receives hidden rows, packed weights and proposal IDs. The exhaustive reference rounds every accumulator update to binary32. Fixture dyadics permit independently replaying the same result using an integer dot. [Reference fixture](../qfn_startup_lmhead_shadow_screen_experiments.py) · [Three-way comparison](../qfn_zero_ulp_verifier_lmhead_early_stop_experiments.py#L264)

Each pair is **Q8_0 / Q6_K**. The “seeded full” column prices the counterfactual unordered execution with those very same draft seeds. Its suffix is evaluated by the test oracle. The verifier's native-read log ends at $a$. The preceding table gives the original Track 70 full unions. Counts are exact. Byte ratios are rounded to five decimals.

| Tile, query IDs | Accepted $a$ | Seeded full union, rows | Reached prefix union, rows | Dense/prefix bytes at QFN width |
|---|---:|---:|---:|---:|
| f7, 0–7 | 0 | 97 / 96 | 13 / 13 | 1.87504 / 1.44961 |
| f7, 0–7 | 1 | 96 / 97 | 24 / 25 | 1.86565 / 1.44348 |
| f7, 0–7 | 2 | 97 / 97 | 37 / 37 | 1.85467 / 1.43740 |
| f7, 0–7 | 4 | 96 / 96 | 60 / 60 | 1.83555 / 1.42589 |
| f7, 0–7 | 7 | 96 / 95 | 96 / 95 | 1.80641 / 1.40873 |
| f7, 8–15 | 0 | 97 / 96 | 13 / 13 | 1.87504 / 1.44961 |
| f7, 8–15 | 1 | 96 / 94 | 24 / 23 | 1.86565 / 1.44450 |
| f7, 8–15 | 2 | 96 / 95 | 36 / 35 | 1.85551 / 1.43841 |
| f7, 8–15 | 4 | 97 / 97 | 61 / 61 | 1.83473 / 1.42540 |
| f7, 8–15 | 7 | 96 / 94 | 96 / 94 | 1.80641 / 1.40921 |
| f15, 0–15 | 0 | 193 / 190 | 13 / 13 | 1.87504 / 1.44961 |
| f15, 0–15 | 1 | 192 / 191 | 24 / 25 | 1.86565 / 1.44348 |
| f15, 0–15 | 2 | 192 / 191 | 37 / 37 | 1.85467 / 1.43740 |
| f15, 0–15 | 4 | 192 / 190 | 60 / 60 | 1.83555 / 1.42589 |
| f15, 0–15 | 7 | 193 / 191 | 97 / 97 | 1.80561 / 1.40776 |
| f15, 0–15 | 15 | 192 / 189 | 192 / 189 | 1.73304 / 1.36461 |

At immediate f15 rejection, the Q8_0 projection changes from 389,738,240 B for Track 70 greedy to 360,221,140 B, a **7.57%** saving. Q6_K saves **5.86%** against its greedy baseline. Most bytes still belong to the shared shadow sweep. With $a=4$ in the second f7 window, 62 native position-row dots require 61 distinct rows on both banks. A repeated-activation test needs 24 dots and 12 distinct rows. A separate packed, zero-residual tile achieves the one-read condition at every reached position on both formats. [Cache and signed-zero checks](../qfn_zero_ulp_verifier_lmhead_early_stop_experiments.py#L321) · [Packed one-read case](../qfn_zero_ulp_verifier_lmhead_early_stop_experiments.py#L366)

### Expected work under geometric acceptance

Assume constant conditional acceptance probability $p\in[0,1)$. A rejection at $t<D$ has mass $p^t(1-p)$, and the bonus has mass $p^D$. Reaching position $t$ has probability $p^t$. The exact expectation and fraction of the full tile are
$$
E[a+1]=\sum_{t=0}^D p^t=\frac{1-p^{D+1}}{1-p},\qquad
\frac{E[a+1]}{D+1}=\frac{1-p^{D+1}}{(D+1)(1-p)}\le\frac1{(D+1)(1-p)}.
$$
For each bank the suite actually runs every $a$, weights the corresponding union counts by these masses, and computes dense bytes divided by **expected bytes**. It prints exact rational expectations and ratios. The factor below divides 16 by the expected number of reached positions. Distinct reads also depend on the proposal, score gaps and overlap. [Expected count from rejection and bonus masses](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L169) · [Exact fraction and bound](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L186) · [Expectation calculation](../qfn_zero_ulp_verifier_lmhead_early_stop_experiments.py#L287)

| $p$ | Expected f7 positions | Expected f15 positions | f15 position factor | Expected f15 union, Q8 / Q6 | f15 dense/expected bytes, Q8 / Q6 |
|---:|---:|---:|---:|---:|---:|
| 0.50 | 1.99219 | 1.99997 | 8.0001× | 24.75562 / 24.87451 | 1.86501 / 1.44354 |
| 0.60 | 2.45801 | 2.49929 | 6.4018× | 30.72712 / 30.76556 | 1.85995 / 1.44055 |
| 0.70 | 3.14117 | 3.32226 | 4.8160× | 40.56602 / 40.46075 | 1.85168 / 1.43566 |
| 0.80 | 4.16114 | 4.85926 | 3.2927× | 58.93319 / 58.52799 | 1.83643 / 1.42662 |
| 0.85 | 4.85006 | 6.17166 | 2.5925× | 74.61282 / 73.92731 | 1.82361 / 1.41901 |
| 0.90 | 5.69533 | 8.14698 | 1.9639× | 98.20968 / 97.07866 | 1.80465 / 1.40772 |

| $p$ | f7 dense/expected bytes, first window Q8 / Q6 | f7 dense/expected bytes, second window Q8 / Q6 |
|---:|---:|---:|
| 0.50 | 1.86509 / 1.44360 | 1.86528 / 1.44405 |
| 0.60 | 1.86038 / 1.44081 | 1.86061 / 1.44133 |
| 0.70 | 1.85354 / 1.43676 | 1.85377 / 1.43732 |
| 0.80 | 1.84343 / 1.43077 | 1.84363 / 1.43134 |
| 0.85 | 1.83667 / 1.42675 | 1.83684 / 1.42732 |
| 0.90 | 1.82845 / 1.42187 | 1.82858 / 1.42242 |

At $p=0.60$–$0.85$, f15 refines **2.50–6.17 positions** on average, a **2.59×–6.40×** reduction in positions. For the runner-up proposals tested here, the 192-row Q8_0 unordered greedy union divided by the expected prefix union gives **2.57×–6.25×** fewer distinct native weights over that range. In a trained run, position-dependent conditional acceptance would replace $p^t$ with the probability of reaching $t$.

## Integration in Llaminar/llaminar

1. **Bind the certificate to the prepared LMHead shard.** Build the Q4_0 shadow and outward metadata at load time from the actual native layout. In `LMHeadStage` use the same selected FINAL_NORM rows, bias, activation packing, accumulation order, global token IDs, masks and prefix-dependent score transforms as the exhaustive greedy path. Establish that each upper bound encloses that final decision score. Route unsupported numerical paths, nonfinite scores, or consumers requiring all logits through their existing native implementation. TP2 owns 124,160 vocabulary entries per rank and TP4 owns 62,080. [LMHead stage and vocabulary ownership at the audited revision](qfn_moe_prefetch_sampling_and_serving.md#L125)

2. **Sweep all $M=D+1$ hidden rows together and defer native seeds until reached.** The available draft ID costs no lookup. Its native score still costs one dot and potentially one 2,100 B or 2,720 B fetch. At 1 TB/s the Q6_K payload alone takes 0.0021 µs. Launch, transaction and collective latency require measurement. To get both one shadow sweep and zero tail native reads, the suite visits the distinct draft IDs' *shadow* rows first in that same sweep. For position $t<D$, keep compact $(i,u_{t,i})$ records whose upper endpoint could reach the draft's **shadow lower endpoint**. Keep earlier pending entries until that endpoint is known. At the bonus, track the best shadow center with the ID tie rule. The running best center minus a global upper bound on the radius width safely filters provisional records even if a later center wins. Compact against the final shadow seed's lower endpoint. On a distributed sweep, each rank may retain a looser local pool or share shadow lower cutoffs separately. The exact seed word at a reached position tightens its pool to $S_t$. Loose certificates can require vocabulary-sized scratch. Eagerly scoring all $D$ drafts before the sweep is another implementation, whose native weight ledger must include the distinct rows in $U_a\cup\{d_0,\ldots,d_{D-1}\}$. [Executable sweep and compaction](../qfn_zero_ulp_verifier_lmhead_early_stop_experiments.py#L121)

3. **Run `ShardLocalArgmaxStage` in causal order.** For $t=0,\ldots,D$, the unique owner reads the seed word and broadcasts its original 4 B. Each rank already knows the draft ID. Initialize each local result with the broadcast pair, including ranks with no other survivor. Refine eligible owned rows, reusing retained weights across positions. Each rank contributes an **8 B** pair (global uint32 ID and original binary32 word) to the canonical max reduction. Reached draft broadcasts use $4\min(a+1,D)$ logical bytes, at most $4D=60$ B for f15. Candidate contributions are $8P(a+1)$ B before pricing the collective topology. A reached bonus needs its own global shadow-center/ID selection and native-score broadcast, accounted separately. Replicated fallbacks allow an empty local candidate pool to participate. [Owner broadcast](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L236) · [Shard maxima](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L243) · [Payloads](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L263) · [Shipped greedy reduction](qfn_empirical_trained_qfn_mi50_audit.md#L306)

4. **Commit through the terminal position.** Compare the reduced ID with $d_t$ only at $t<D$. On equality append the accepted ID and native word, then advance. On mismatch append the completed correction and stop. If every draft matches, select the bonus shadow-center winner, read that row in native precision, refine its survivors and append the result. Publish the accepted count and terminal hidden/state using the verifier's existing commit and rollback semantics. The early stop saves LMHead native refinement. All grouped target hidden states and the shared shadow sweep have already been computed in this schedule. Preserve per-request masks, penalty history, row ordering and typed KV/GDN/conv/QSA/PLE state publication. [Grouped verifier and state publication](qfn_mtp_branching_strategy.md#L40) · [Bonus sentinel](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L269) · [Shadow seed fallback](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L277)

## Where the guarantee ends

- **Arbitrary single-position hints.** A prior token can be wrong. Read it first and take the singleton shortcut if certified. Otherwise use Track 70's ordinary shadow-center seed and certified fallback, retaining the hint read. The charged set fits inside the baseline reads plus one and returns the native winner and word. On the worst-scoring fixture hint, draft-cutoff-only refinement would read **4,096** rows on either bank. The protected fallback read **13** against an ordinary 12. [Single-hint guarantee](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L222) · [Adversarial hint experiment](../qfn_zero_ulp_verifier_lmhead_early_stop_experiments.py#L241)
- **Bonus and correction.** At $D$ the draft list is exhausted. An invented high cutoff can discard even a sole vocabulary row. Reading the shadow-center winner supplies an exact witness. At a rejection, seeing native scores 0 and 1 for the seed and first challenger proves the seed loses. The unseen third score may be 0 or 2 under the same upper endpoint 2. Those completions require correction IDs 1 and 2 respectively. Finish every row still eligible under the chosen certificate at $a$. A stronger, newly certified cutoff can eliminate additional rows. [Missing-witness example](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L282) · [Rejection](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L288) · [Indistinguishable partial replays](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L297)
- **Stochastic acceptance.** For $T>0$, $p_{\rm target}(d)=\exp(z_d/T)/Z$. Removing any finite-logit competitor strictly lowers $Z$ and increases the retained token's probability. At $T=1$, logits $(\log2,0)$ certify the second row DefOut for greedy, yet pruning it changes $Z$ from 3 to 2. With proposal probability 1 on the first ID, $\min(1,p_{\rm target}(d)/q(d))$ changes from $2/3$ to 1. Exact stochastic verification requires accounting for that mass and the residual draw on rejection. [General partition barrier](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L309) · [Acceptance-probability witness](../MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean#L324)
- **Device qualification.** The byte model assumes one shared cold shadow scan and a native cache that lasts through the reached prefix. It excludes workspace traffic, radius/row alignment overhead beyond the stated layout, cache-line overfetch, score broadcasts, reductions, and sequential launch/synchronization time. Measure those costs, achieved bandwidth, per-position survivors, union misses, and full-step latency on trained verifier tiles. Validate equality against the exhaustive backend with original binary32 words across device ties. The reported ratios are modeled weight traffic. [Track 70 traffic assumptions](qfn_startup_lmhead_shadow_screen.md#L120)

## Reproduction

Run from the repository root with the cached Lean dependencies. The Python suite uses the standard library and imports the existing Track 70 fixture and codecs. The two f7 windows and one f15 window give 32 acceptance-index cases per bank, for 128 TP2/TP4 transactions over both banks before the additional boundary tests.

```bash
export PATH="$HOME/.elan/bin:$PATH"
lake env lean --trust=0 -DwarningAsError=true MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean
(cat MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean && echo '#lint only docBlame' && echo '#lint only docBlameThm') |
  lake env lean --trust=0 -DwarningAsError=true --stdin -
grep -c '^theorem ' MLResearch/QFNZeroULPVerifierLMHeadEarlyStop.lean
python3 -B -Werror qfn_zero_ulp_verifier_lmhead_early_stop_experiments.py
```
