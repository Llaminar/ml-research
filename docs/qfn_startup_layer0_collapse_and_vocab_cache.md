# Track 73 · Exact Layer-0 collapse, token prefix caches and the Layer-1 causal boundary

At the first attention mixer, four copies of one token embedding give a 4× reduction in the real-arithmetic HC-down and HC-injection projections. A different optimization stores the original kernel's output words for frequent token IDs. A Tier 2 hit then skips **97,566,720 dense GEMM FLOPs** before the first causal convolution. Under uniform layer timing, eliminating even the entire first layer gives at most **48/47 = 1.021277×** end-to-end speedup. The FP32 fidelity of the cache depends on the stored representation. The Layer-1 PLE current tap has its own, stricter input-dependence condition. [Numerical profile](qfn_live_numerical_profile_q4kxl.json) · [Architecture and capture](qfn_empirical_trained_qfn_mi50_audit.md#L707)

## A. Where the four rows coincide

The suite reads §A of the Q4_K_XL profile, schema `qfn.live_numerical_profile.v1`. The capture used an unsplit CPU FP32 reference, with 595 prefill rows and 63 decode rows. The following values are the stored summaries. Architectural replication establishes equality for each ordinary token, including tokens outside the capture. [Profile](qfn_live_numerical_profile_q4kxl.json) · [Embedding and dispatch audit](qfn_mi50_hc_fusion_and_prefill_moe.md#L143)

| Phase | Site | Branch L2 means, in stream order | Normalized singular values | Effective rank | Mean off-diagonal cosine |
|---|---|---|---|---:|---:|
| Prefill | `H0_expand` | [0.2326, 0.2326, 0.2326, 0.2326] | [1, 0, 0, 0] | 1.000 | 1.000 |
| Prefill | `L00_attn` | [0.2326, 0.2326, 0.2326, 0.2326] | [1, 0, 0, 0] | 1.000 | 1.000 |
| Decode | `H0_expand` | [0.1979, 0.1979, 0.1979, 0.1979] | [1, 0, 0, 0] | 1.000 | 1.000 |
| Decode | `L00_attn` | [0.1979, 0.1979, 0.1979, 0.1979] | [1, 0, 0, 0] | 1.000 | 1.000 |

For token $v\in\{0,\ldots,248319\}$, $H_{b,i}=e_v[i]$ gives $H=\mathbf1_4 e_v^\top$. A nonzero embedding gives rank one, unit cosine for every pair, and zero population variance across branches in every channel. The zero embedding also has zero variance and has rank zero. At the input to `L00_ffn` the second normalized singular value already reaches 0.41682 PF and 0.40579 DEC. The startup proof therefore applies before the first attention write. [expanded_rank](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L33) · [startup_geometry](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L43)

Set $\hat e_v=e_v/\sqrt{\sum_i e_v[i]^2/d+\epsilon}$ with $d=2560$. Replication gives the same RMS denominator on each branch. Each learned gain $\gamma_b$ still matters. Their measured branch RMS values at `L00_attn` are 1.05215, 1.04667, 1.04696 and 1.05053. For either matrix $W$, the effective column at $(o,i)$ is $\sum_b W_b[o,i]\gamma_b[i]$. Exchanging the finite sums gives

$$
\sum_b W_b(\gamma_b\odot\hat e_v)
=\left(\sum_b W_b\,\mathrm{diag}(\gamma_b)\right)\hat e_v.
$$

This yields a $320\times2560$ down matrix and a $4\times2560$ injection matrix. The following quarter-scales, SiLU, HC-up and sigmoids use their original definitions. The per-channel read is $h_{\mathrm{read},0}(v)=\big(\sum_b w_{\mathrm{pre},0,b}(v)\odot\gamma_b\big)\odot\hat e_v$. The gates can vary between token IDs. The effective matrices depend only on startup weights and require **zero vocabulary entries**. [collapse_projection](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L61) · [down_injection_collapse](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L70) · [read_factorization](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L78)

| Projection | Original FLOPs/token | Folded FLOPs/token | Original FP32 weight B | Folded FP32 weight B |
|---|---:|---:|---:|---:|
| HC-down | 6,553,600 | 1,638,400 | 13,107,200 | 3,276,800 |
| HC-injection | 81,920 | 20,480 | 163,840 | 40,960 |
| **Combined** | **6,635,520** | **1,658,880** | **13,271,040** | **3,317,760** |

Each matrix element costs two dot-product FLOPs and four bytes in this FP32 ledger. HC-up adds 6,553,600 FLOPs per token in either schedule. [collapse_ledger](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L84)

**Why the fold needs a numerical acceptance test.** Take $h=2^{24}$, branch rows $(h,1),(-h,0),(0,0),(0,0)$, unit gains and unit inputs. In binary32, the first branch's $h+1$ rounds to $h$. Cancellation then gives `0x00000000`. Folding by column first gives $(0,1)$ and the final word `0x3f800000`. The reference and folded paths compute the same real number. Deployment at a specified Kullback–Leibler divergence (KLD) tolerance requires separate evidence on the final distributions. For example, an enclosure of the final logit-error spread by $2\rho$ gives a conditional KL bound of $\rho^2/2$ nats. Package A supplies no such enclosure for this fold. [folded_binary32_witness](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L92) · [Conditional logit-spread certificate](../MLResearch/GQAEntropyPhaseWaveletAndReuse.lean#L841)

## B. What a frequent-token hit buys

For fixed model weights and a fixed dispatched row kernel, ordinary embedding lookup, the first HC mixer, the row-local input normalization and GDN input projections all factor through token ID. Position, RoPE, prompt and GDN state enter none of these row functions. The first causal `conv1d` consumes Q/K/V with earlier rows. Z, α and β are companion projections required downstream. A hit restores the record at the original position, with the original causal state. The residual writer can obtain the four original embedding rows from $e_v$. Any additional live intermediates exposed by a particular backend must also be reproducible or included in its record. [prefix_token_quotient](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L103) · [Original-order replay and live fields](qfn_mi50_hc_fusion_and_prefill_moe.md#L39)

For any subset $S$ of vocabulary IDs, fill `table[v]` with the original kernel's words at the chosen cut. On a hit the XOR of the cached and live records is zero in every bit. On a miss the original kernel runs. A single table serves decode and prefill when both implement the same word function, including reduction order, rounding and publication format. A backend that changes arithmetic with batch size needs a matching table or a word-equivalence proof across dispatches. [exact_cache_replay](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L110)

| Cut | Vector elements per ID | Four post gates | Packed B/ID | Dense GEMM FLOPs saved/hit |
|---|---:|---:|---:|---:|
| Tier 1, $(h_{\rm read},w_{\rm post})$ | 2,560 FP16 | 16 B | **5,136** | **13,189,120** |
| Tier 2, $(Q,K,V,Z,\alpha,\beta,w_{\rm post})$ | 16,480 FP16 | 16 B | **32,976** | **97,566,720** |

Tier 1 bypasses branch RMS normalization, HC-down, SiLU, HC-up, HC-injection, the gate functions and the four-branch read. Tier 2 adds $2048+2048+6144+6144+48+48=16480$ projection outputs, worth $2(2560)(16480)=84,377,600$ additional GEMM FLOPs. Both hit counts use the original dense prefix as baseline. If misses already use the weight fold, the incremental counts relative to that path become 8,212,480 and 92,590,080 FLOPs/hit. Nonlinear and normalization work is additional. [tier_one_law](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L129) · [tier_two_law](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L137)

| Entries $K$ | Tier 1 packed B | Tier 1 MiB | Tier 2 packed B | Tier 2 MiB |
|---:|---:|---:|---:|---:|
| 4,096 | 21,037,056 | 20.0625 | 135,069,696 | 128.8125 |
| 16,384 | 84,148,224 | 80.2500 | 540,278,784 | 515.2500 |
| 248,320 | 1,275,371,520 | 1,216.2891 | 8,188,600,320 | 7,809.2578 |

**Strict parity fixes the payload format.** The mixed-format sizes assume FP16 vector words at the consumer boundary, or exact FP16 representability. A general FP32 reference requires 10,256 B/ID at Tier 1 and 65,936 B/ID at Tier 2 when all vector and gate words are stored directly. At $K=4096$ these cost 40.0625 and 257.5625 MiB. For example, narrowing FP32 `0x3f800800` to FP16 and widening produces `0x3f800000`. The suite compares full native-format byte records in a reduced-width kernel with seven hits and two misses across two histories for each tier and format. Each replay has **zero differing bits**. These are synthetic word tests. The capture provides summary statistics rather than raw per-token QFN output words. Table sizes count the entries alone; an ID directory, alignment and startup fills add implementation costs. [Verification suite](../qfn_startup_layer0_collapse_experiments.py)

### Selection and coverage

For equal-size records and equal hit benefit, $H(S)=\sum_{v\in S}p_v$. Any omitted ID with greater probability than a resident improves coverage under a swap. Pairing the two set differences proves global optimality among all $K$-sets, including ties. With $n$ arrivals of marginal law $p$, expected hit work avoided is $nH(S)$ times the relevant FLOP count. The profile contains no deployment token-frequency histogram. The table uses a finite Zipf law $p_i=i^{-s}/\sum_{j=1}^{248320}j^{-s}$ as a sensitivity calculation. [top_k_hit_optimal](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L121)

| Zipf exponent $s$ | Coverage at 4,096 | Coverage at 16,384 |
|---:|---:|---:|
| 0.8 | 39.5285% | 54.7100% |
| 1.0 | 68.4255% | 79.0889% |
| 1.2 | 89.7490% | 94.1815% |

### Table fetch versus saved prefix time

A hit saves time exactly when $E/BW_{\rm table}<t_{\rm prefix,saved}$ in the serial fetch model. Use effective table bandwidth for potentially scattered reads. Directory probes and scatter overhead, if present, belong on the fetch side. For example, at an assumed 500 GB/s, the packed payload alone takes **10.272 ns** at Tier 1 and **65.952 ns** at Tier 2. The saved time comes from the actual compute and memory critical path; adding overlapping GEMM and weight-read durations would double-count work. [lookup_break_even](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L146)

The cold-weight comparison charges one shared pass per $M$ rows and one entry read per hit, with all $M$ rows hitting. Tier 1 counts the 13,271,040 B FP32 down/injection pass. Tier 2 adds 84,377,600 B for two-byte GDN weights, for 97,648,640 B. Both omit HC-up from this subtotal. The number 84,377,600 is also the GDN FLOP count because this model charges two bytes per weight and two FLOPs per weight per row. GGUF packing, tensor parallelism and warm weights change the traffic. [cold_pass_crossover](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L153) · [Packed HC example](qfn_activation_hc_traffic.md#L125)

| $M$ per pass | Tier 1 table B/batch | Tier 1 weight B / table B | Tier 2 table B/batch | Tier 2 weight B / table B |
|---:|---:|---:|---:|---:|
| 1 (decode) | 5,136 | 2,583.93× | 32,976 | 2,961.20× |
| 8 | 41,088 | 322.99× | 263,808 | 370.15× |
| 16 | 82,176 | 161.50× | 527,616 | 185.08× |
| 512 | 2,629,632 | 5.05× | 16,883,712 | 5.78× |
| 595 (PF595) | 3,055,920 | 4.34× | 19,620,720 | 4.98× |

The exact positive-traffic-saving cutoffs are $M\le2583$ and $M\le2961$ for these two subtotals. PF595 amortizes the Tier 2 pass to 97,648,640/595 B per row. Even one miss can still require that entire pass. A partially hitting prefill batch saves the compute on hit rows only if the execution path actually removes those rows from the GEMM. A bandwidth figure or Zipf hit rate alone cannot predict the latency of that batch.

## C. What the Layer-1 current tap measures

PLE runs once between `L00_ffn` and `L01_attn`. Package A records a depthwise weight array of shape $10240\times4$. The last stored column is the current token, **tap index 3, lag zero**. For a consecutive four-row window the offsets are $(-3,-2,-1,0)$. QFN's PLE uses dilation three, so its four samples come from token offsets **$(-9,-6,-3,0)$**. The same four-term algebra applies to both windows. [Layer selection](qfn_empirical_trained_qfn_mi50_audit.md#L716) · [PLE window and n-gram history](qfn_mtp_branching_strategy.md#L23)

| Package A measurement | Prefill | Decode |
|---|---:|---:|
| Combined PLE norm / trunk norm | 0.485936 | 0.374820 |
| Convolution activation norm / trunk norm | 0.477290 | 0.374750 |
| Gated component norm / trunk norm | 0.035190 | 0.023470 |
| Conv / (conv + gated), using reported component norm ratios | 93.13% | 94.11% |
| Conv / combined PLE, using reported norm ratios | 98.22% | 99.98% |

These two denominators explain the audit's **93–100% convolution dominance**. Kernel energy is another statistic. From oldest to current, the four printed RMS magnitudes are $(0.00277,0.00294,0.00368,0.03814)$. Each tap's squared-weight sum is $10240\,\mathrm{RMS}^2$. Cancelling the common channel count gives the exact fraction **14,546,596/14,845,185 = 97.988647%** for the current tap and **298,589/14,845,185 = 2.011353%** for history. Rounding to two decimal places gives **97.99% / 2.01%**. The fractions are exact for the printed inputs. [current_energy_fraction](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L196) · [profiled_tap_energy](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L205) · [Audit §9.2](qfn_empirical_trained_qfn_mi50_audit.md#L750)

For each channel, let $x_j$ be the row at offset $(j-3)\delta$, where $\delta$ is dilation. The exact preactivation is
$$
y=c_3x_3+\sum_{j=0}^2c_jx_j,\qquad
(y-c_3x_3)^2 \le
\left(\sum_{j=0}^2 c_j^2\right)\left(\sum_{j=0}^2 x_j^2\right).
$$
Proportional history and tap vectors attain equality. Summing the bound over channels bounds squared output norm error. Actual output error also depends on activations and cancellation. With arbitrary histories, a function of the current input alone reproduces the convolution for every window exactly iff all three historical taps vanish. [causal_split](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L168) · [truncation_error](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L211)

**When can tap 3 move to startup?** If the channel input has the form $x_3=x_{\rm ple}(v)$, prepare $c_3x_{\rm ple}(v)$ by token ID; earlier-row selection and accumulation still run in sequence order. For $c_3\ne0$ this condition is necessary as well as sufficient, since dividing a proposed token-only contribution by $c_3$ recovers the input. A strict FP implementation must also preserve the original multiply/add rounding, including any fused multiply-add with a live accumulator. [current_tap_fold_iff](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L184)

The deployed PLE graph has stronger dependencies. Its lexical preparation uses an ordered tuple of 16 n-gram indices, its gate consumes a normalized trunk query, and Package A lists `gated.bin`, `normalized.bin`, `prior_history.bin` and `residual.bin` as convolution-stage inputs. Even the current normalized trunk row can depend on earlier tokens through Layer 0. The evidence supports caching a token-local component **when identified**, or lexical preparation by its full tuple. It does **not** certify startup caching of QFN's full current convolution contribution by a single token ID. The state-dependent gate and historical rows require runtime values. [gate_state_obstruction](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L231) · [PLE tuple and gate dependencies](qfn_moe_ffn_hc_optimizations.md#L166) · [Recorded stage manifest](qfn_live_numerical_profile_q4kxl.json)

For a binary32 counterexample, take a scalar fixture whose coefficients equal the published RMS magnitudes rounded to binary32. Hold the current input at one and change only the oldest history input from zero to one. The preactivation changes from `0x3d1c38b0` to `0x3d27913e`; dropping history returns the first word for both. The fixture establishes a strict word obstruction using the observed energy proportions. RMS columns summarize many channels and give no individual trained channel's four coefficients. [history_word_obstruction](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L223)

## D. End-to-end time and the Track 70 comparison

Take a baseline transaction of duration $T$, eligible prefix share $f$, and a cost-weighted hit fraction $H$ (ordinary hit rate for equal-cost tokens). Free hits remove $TfH$ milliseconds. The speedup $1/(1-fH)$ is bounded by $1/(1-f)$ for $0\le H\le1$, $0\le f<1$. If the layers are uniform and the eligible work is contained in Layer 0, $f\le1/48$. Perfect coverage saves at most **2.0833% of latency** and increases throughput by at most **2.1277%**. Layer count alone cannot establish a measured Layer-0 fraction for heterogeneous layer timings. [amdahl_time_ratio](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L244) · [full_hit_ceiling](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L250) · [uniform_layer_ceiling](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L257)

The separate two-RTX-3090 `f15` audit prices a 24.22 ms transaction, including 4.647 ms of Q6_K LMHead and 4.331 ms of PeerPush. Reserving those times and distributing the entire remainder over 48 uniform layers leaves **0.317542 ms/layer**, or **1.3111%** of $T$. The eligible prefix is smaller again because Layer-0 causal convolution, GDN recurrence and MoE still execute. Even assigning all 0.317542 ms to the prefix gives at most **1.013285×**, below **1.015×**. The estimate assumes serial, non-overlapping charges on the same critical path. [charged_prefix_budget](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L265) · [charged_f15_ceiling](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L275) · [GPU time breakdown](qfn_empirical_trained_qfn_mi50_audit.md#L690)

A roughly **0.5–1.5%** gain is a planning range whose value depends on the workload. For example, at $K=16384$, Zipf $s=1$ gives $H=0.790889$. If half the remaining average layer time is eligible, free hits give **0.5185%** less wall time, or **1.005212×** speedup. At the other extreme, even making the entire average layer eligible at $H=1$ only reaches the charged ceiling above. Fetch overhead or weight-resident prefill can erase the gain. A before/after end-to-end run would be needed to report an observed improvement.

| Counterfactual on the same 24.22 ms `f15` baseline | Time saved per transaction |
|---|---:|
| Eliminate a complete $1/48$ uniform layer, before charging head/peer | ≤0.504583 ms |
| Eliminate one uniform layer after charging head/peer | ≤0.317542 ms |
| Halve the measured LMHead time | 2.323500 ms |

Track 70's head accounts for $4.647/24.22=19.1866\%$, or **19.2%** rounded. Halving its time saves **4.60479×** the most generous Layer-0 milliseconds; using 19.2% gives **4.608×**. In general $f_{\rm LM}\ge9f_0$ gives **at least** $4.5\times$ the savings for $f_0>0$. Exactly nine gives equality; a strict share inequality gives the strict $>4.5\times$ result observed for these inputs. The comparison prices a hypothetical 50% head reduction. [priority_dominance](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L286) · [head_priority_f15](../MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean#L299)

## Reproduce

From the repository root, the following commands check the four groups of seven public theorems, documentation for definitions and theorems, and the Python data and word tests. Both Lean invocations use the cached dependencies. The numerical suite runs offline on Python 3.10+ and does not time the host.

```bash
export PATH="$HOME/.elan/bin:$PATH"
module=MLResearch/QFNStartupLayer0CollapseAndVocabCache.lean
grep -c '^theorem ' "$module"
lake env lean --trust=0 -DwarningAsError=true "$module"
{ cat "$module"; printf '\n#lint only docBlame\n#lint only docBlameThm\n'; } |
  lake env lean --trust=0 -DwarningAsError=true --stdin -
python3 -B -Werror qfn_startup_layer0_collapse_experiments.py
```
