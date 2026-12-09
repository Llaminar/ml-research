# Track 71 · Startup gain absorption, sorted K32 blocks and the interior output projection

The 36 GDN output projections can absorb **221,184 static gain multiplications per token** in real arithmetic. The same column operation applies to both HC gate projections at all 96 sites. At **L00 attention**, identical input streams also reduce the two FP32 weight arrays from **13,271,040 to 3,317,760 bytes**. At interior QSA layers, changing the channel basis preserves the cancelling signal. On held-out L31 prefill, a 0.4563% Q8_0 activation error became a 2.7583% projection error. These observations favor a startup gain fold, a smaller entrance matrix and higher activation precision on sensitive interior projections. [Gain count](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L37) · [Entrance payload](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L93) · [Held-out data](qfn_batch20_outofsample_validation.json)

## A. Which gains can move?

Let $g=\operatorname{SiLU}(z)$ be the gate for the **current token**, and let $\hat y$ be the output of headwise RMS normalization before the learned gain. For any real output row $w$,

$$
\sum_j w_j g_j(\gamma_j\hat y_j)
=\sum_j(w_j\gamma_j)(g_j\hat y_j).
$$

The proof uses scalar associativity and commutativity after normalization. It therefore permits the actual RMS stabilizer, signed gains and a changing gate. Across 48 value heads of width 128, the eliminated pass contains 6,144 multiplies per GDN layer. The count measures scalar operations in the explicit formula. Latency depends on fusion, weight traffic and the cost of producing the new layout. [GDN fold](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L29) · [Operation count](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L37)

Write $(Px)_j=x_{p(j)}$ and let $d_j>0$ in the new coordinates. Then $(Pg)\odot(DPx)=DP(g\odot x)$, and the matching columns are $W'_{:,j}=W_{:,p(j)}/d_j$. This proves $W'((Pg)\odot(DPx))=W(g\odot x)$ for every permutation and positive diagonal. The activation entering the gate and the gate values themselves have distinct roles. For the orthogonal $H=\left(\begin{smallmatrix}1&1\\1&-1\end{smallmatrix}\right)/\sqrt2$ and $g=x=(1,0)$, $H(g\odot x)=(1,1)/\sqrt2$, $(Hg)\odot(Hx)=(1/2,1/2)$, and $g\odot Hx=(1,0)/\sqrt2$. [Monomial gate law](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L40) · [Orthogonal counterexample](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L55)

### HC entrance and the remaining 95 sites

Apply each branch's learned gain to the matching input columns of both **down** and **inject**. The computed logits still feed the token-dependent SiLU, up projection and sigmoid on the read path and the token-dependent sigmoid on the write path, with their original factors of four. The live profile records positive token variation in both gates at all 96 sites in prefill and decode. [Two-projection fold](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L76) · [Architectural equations and dynamic gates](qfn_empirical_trained_qfn_mi50_audit.md#L707)

| Live Q4_K_XL measurement | Values | Population |
|---|---|---|
| Branch RMS max/min | 1.0052× minimum, 2.1818× median, 5.7457× maximum | 96 sites plus output HC |
| L00 FFN branch RMS | 0.44065, 0.59973, 2.53184, 0.46218 | Ratio 5.7457× |
| L01 attention branch RMS | 0.48208, 1.04959, 1.81589, 0.73006 | Ratio 3.7668× |
| Final HC channel extrema | 0.632812 to 13.375, or 21.136× | Individual entries in `output_hc_norm_static` |
| Final HC branch RMS | 2.55122, 4.11299, 5.01068, 4.00608 | Ratio 1.9640× |
| H0 expansion and L00 attention | Normalized singular values [1, 0, 0, 0], off-diagonal cosine 1.0 | 595 prefill tokens and 63 decode steps |
| L00 FFN state | Mean effective rank 1.5194 | First post-attention prefill state |

The suite recomputes all 97 ratios from the published four-tuples, tolerating their decimal rounding. It also checks the final branch RMS values against the separate package B channel statistic. Signed weights occur in the site vectors, so balancing uses magnitudes and the folded columns carry the signs. [Live packages A and B](qfn_live_numerical_profile_q4kxl.json) · [HC checks](../qfn_startup_gain_fold_monomial_experiments.py#L28)

The embedding broadcast gives the stronger entrance hypothesis $H_0=[e_v,e_v,e_v,e_v]$. For either projection and each output row, precompute $\bar W=\sum_b W_b\operatorname{diag}(\gamma_b)$. Then $\sum_b W_b(\gamma_b\odot\hat e)=\bar W\hat e$. Identical normalized inputs justify the shared operand. Cosine alone would establish only collinearity. The shapes change from $320\times10240$ to $320\times2560$ and from $4\times10240$ to $4\times2560$. Together these projections occupy 13.27 and 3.32 **decimal MB** in FP32. Preserve the four branch outputs and their subsequent writes. After the first write the measured state already has a second singular direction. [Entrance identity](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L86) · [Byte counts](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L93) · [State geometry](qfn_empirical_trained_qfn_mi50_audit.md#L720)

### GDN sensitivity in the held-out capture

| Held-out prefill statistic | Across 36 GDN layers | L00 |
|---|---:|---:|
| Worst-case relative gain bound, layer p50 | Median 6.03× | p50 12.01×, p90 28.81× |
| Realized Q8_0 relative directional Jacobian, layer p50 | Median 2.0396×, range 1.1860–6.2052× | p50 6.2052×, p90 16.4725× |
| Forward output/input norm ratio, layer p50 | Median 79.45× | 26.12× |

The suite joins the 36 held-out records to the GDN layer IDs and head counts in the live profile. The median of the published rounded bound records is 6.025×, consistent with the summary's 6.03×. The forward ratio measures absolute stretch. The relative directional Jacobian divides by both input and output signal norms. A fold moves the gain past the gate while preserving that real sensitivity. [Held-out Jacobian records](qfn_batch20_outofsample_validation.json) · [Live layer and head records](qfn_live_numerical_profile_q4kxl.json) · [Audit §10.2](qfn_empirical_trained_qfn_mi50_audit.md#L860)

## B. Choosing how much gain to fold

For positive calibrated channel magnitudes $a_j,w_j$, the transformations $x'_j=d_jx_j$ and $W'_{:,j}=W_{:,j}/d_j$ give scales $a_jd_j$ and $w_j/d_j$. Their product is fixed, hence

$$
a_jd_j+w_j/d_j\ \ge\ 2\sqrt{a_jw_j},\qquad
d_j^*=\sqrt{w_j/a_j}.
$$

Equality holds exactly at the displayed positive minimizer. Summing the coordinatewise inequalities proves the same choice minimizes the additive scale objective over all positive diagonals. Starting from a full-folded effective column of magnitude $\gamma_j>0$ and unit activation envelope gives $d_j^*=\sqrt{\gamma_j}$. For arbitrary inputs, a projection error includes $W'\delta x'$, $\delta W'x'$ and $\delta W'\delta x'$. Their directions and the block grids determine the measured error. [Invariant product](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L103) · [Lower bound](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L107) · [Equality condition](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L117) · [Pure gain](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L137)

**A single spiked weight block.** Start with 32 unit weights and fold gains $(M,1,\ldots,1)$, using $M=107/8=13.375$ from the final HC channel maximum. This synthetic block isolates the effect of that observed amplitude. The ideal absmax/127 step rises from $1/127$ to $M/127$, including on each of the 31 quiet lanes. Their aggregate squared half-step bound rises by **$M^2=178.890625$**. A uniform-cell noise model with variance $\Delta^2/12$ gives the same scale factor. [K32 step](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L148) · [Quiet-lane budget](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L158)

The realized squared-error ratio has a different answer. On an ideal real grid the unfolded quiet weight has code 127 and zero error. After the fold its code is 9 and the absolute error is exactly $53/1016$. With the actual binary16 scale store in the Python reference, quiet-lane SSE rises from $1.15484\times10^{-7}$ to **0.08521345**. An FP16/FP32 weight path avoids the shared K32 grid. Rounding to its destination precision can still change individual products. A permutation inside this single block preserves its maximum. Other blocks supply the space needed to group several spikes. [Exact rational residual](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L167) · [Q8_0 implementation](../qfn_startup_gain_fold_monomial_experiments.py#L158)

## C. Why ascending blocks minimize every monotone peak cost

Take $G$ blocks of width $B>0$ and write $s_1\le\cdots\le s_{GB}$ for the ordered nonnegative channel scales. For any one of the $(GB)!$ permutations, order its block maxima as $m_1\le\cdots\le m_G$. The $k$ blocks with the smallest maxima contain **$kB$ distinct channels** with value at most $m_k$. Consequently $s_{kB}\le m_k$ for each $1\le k\le G$. The sorted layout attains $s_{kB}$ as its $k$-th maximum. Ties preserve all inequalities. The zero-based endpoint in Lean is $(k+1)B-1$. [Lane bound](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L185) · [Sorted endpoint](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L190) · [Capacity injection](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L203) · [Order statistic](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L216)

Applying any nondecreasing $\phi$ to each inequality and summing proves **global** minimality of $\sum_g\phi(M_g)$, including both the linear and squared costs. A shared permutation can sort one scalar envelope per channel, for example a calibrated upper envelope across rows. Individual rows can have different scale rankings. The theorem certifies the chosen envelope objective. The Python checks every index permutation of a six-lane example with ties, then compares each order statistic across 384 seeded K32 layouts. [Global monotone theorem](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L236) · [Linear and squared costs](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L250) · [Enumeration](../qfn_startup_gain_fold_monomial_experiments.py#L212)

**When 32× is exact.** Put one spike $M$ in each of 32 blocks of width 32, with quiet scale $q\in[0,M]$. Transposition gathers the spikes into one block. The two squared-maximum sums are $32M^2$ and $M^2+31q^2$. Above the common floor $32q^2$, the former excess is exactly **32 times** the latter. The total-cost ratio is 32 for $q=0<M$, or +15.0515 dB at fixed signal power. At $q=1,M=13.375$ it is **27.274× (+14.36 dB)**. With $G$ same-height spikes, a packed layout needs $\lceil G/32\rceil$ spike blocks. Thus the exact 32× claim for one packed block requires the appropriate occupancy and background. [Packed spike proof](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L259)

### Measured K32 quantization on identical projections

The deterministic benchmark uses 16 random sign rows, 24 input tokens, 1,024 columns and one gain of 13.375 per block. Each strategy represents the same real dot, checked for every row and token. Both operands use 32-lane Q8_0 with FP32 absmax/127, codes rounded to nearest with half ties away from zero, and an FP16 stored scale. The decoded dot uses accurate summation to isolate operand error. SNR is $10\log_{10}(\sum y^2/\sum(\hat y-y)^2)$ over the indicated tensor. The output reference is common across all four rows.

| Operand layout | Weight SNR (dB) | Activation SNR (dB) | Projection output SNR (dB) |
|---|---:|---:|---:|
| Unfolded, gain on activation | 84.29 | 38.60 | 38.14 |
| Full fold, gain on weight | 33.91 | 48.50 | 34.02 |
| Square-root split | 43.75 | 42.84 | 46.98 |
| Square-root split plus sorted K32 permutation | 81.68 | 48.60 | **48.49** |

Sorting the balanced operands recovers **5.76 dB** on activations and **1.52 dB** on projection outputs. The combined change gains **14.48 dB** of output SNR against the naive full fold on this fixture. These numbers measure the stdlib reference implementation on synthetic values. The trained-model JSONs supply the spike amplitude and the separate empirical measurements above and below. [Four-way benchmark](../qfn_startup_gain_fold_monomial_experiments.py#L240)

A second deterministic vector realizes the sharp **+15.0515 dB** as a rounding experiment. Give each block one 127. Of the other 992 channels, one holds $127/16$, 31 hold $\delta=1/(16\cdot31)$, and 960 are zero. Initially the step is one. After sorting, the 32 intermediate entries fill one block with step $1/16$, and all 32 spikes fill another. The tiny entries round to zero in both layouts. The intermediate peak becomes exact after sorting. The two squared errors are $(1/16)^2+31\delta^2$ and $31\delta^2$, whose ratio is 32. The suite obtains 0.004032258065 and 0.0001260080645 with the stored scales. [Measured SNR witness](../qfn_startup_gain_fold_monomial_experiments.py#L272)

## D. What remains at an interior QSA output projection

For $y$ after the gate define $c_O(y)=\|W_Oy\|_2/\|y\|_2$. The output relative error divided by input relative error is $s(e)/c_O(y)$, where $s(e)=\|W_Oe\|_2/\|e\|_2$. A compensated monomial transform preserves the **output vector and its norm** exactly. A change in the norm of the input coordinates can change the numerical value of $c_O$ in those coordinates. Meaningful noise comparisons therefore specify how error power transforms. [Signal identity](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L291) · [Energy invariance](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L296)

| QSA layer | Stable rank | Condition number | Isotropic stretch | Held-out PF $c_O$, p50 | Held-out PF Q8_0 gain, p50 |
|---|---:|---:|---:|---:|---:|
| L03 | 271.337 | 10.693 | 0.9570 | 0.8206 | 1.1642 |
| L07 | 327.448 | 16.906 | 1.0019 | 0.5123 | 1.9554 |
| L11 | 290.282 | 11.422 | 1.0259 | 0.4712 | 2.1997 |
| L15 | 395.240 | 13.419 | 1.0643 | 0.2651 | 4.0436 |
| L19 | 245.112 | 14.494 | 1.0426 | 0.3557 | 2.9974 |
| L23 | 154.306 | 16.645 | 1.0396 | 0.2855 | 3.7774 |
| L27 | 227.857 | 21.725 | 1.0728 | 0.2401 | 4.5275 |
| L31 | 314.768 | 25.336 | **1.0966** | **0.1837** | **6.0482** |
| L35 | 195.507 | 23.516 | 1.0842 | 0.3038 | 3.6172 |
| L39 | 251.313 | 16.649 | 1.1003 | 0.3606 | 3.0588 |
| L43 | 560.384 | 17.580 | 0.9982 | 0.2120 | 4.7538 |
| L47 | 198.459 | 14.482 | 1.0237 | 0.5972 | 1.7145 |

For each row the suite reconstructs stable rank as $\|W\|_F^2/\sigma_{\max}^2$, condition as $\sigma_{\max}/\sigma_{\min}$ on the reported spectrum, and $s_{\rm iso}=\|W\|_F/\sqrt{6144}$. It compares the static spectra across captures and the prompt595 signal medians against the live profile. Even at the smallest stable rank, a rank-16 approximation can capture at most $16/154.306=10.37\%$ of the squared Frobenius norm. These matrices give little support for a generic low-rank SVD substitute. [Held-out and prompt595 spectra](qfn_batch20_outofsample_validation.json) · [Live QSA projections](qfn_live_numerical_profile_q4kxl.json) · [Spectrum checks](../qfn_startup_gain_fold_monomial_experiments.py#L105)

| L31 population | Rows | FP16 post-gate gain | Q8_0 post-gate gain | Q8_0 input error | Q8_0 output error |
|---|---:|---:|---:|---:|---:|
| Prompt595 prefill | 595 | 6.091× | 5.848× | 0.4661% | 2.7285% |
| Prompt595 decode subset | 15 | 5.794× | 5.549× | 0.4703% | 2.6370% |
| Held-out prefill | 554 | 6.252× | 6.048× | 0.4563% | 2.7583% |
| Held-out decode | 31 | 6.547× | 6.443× | 0.4485% | 2.8505% |

Each column reports its own median. The 5.85–6.44× Q8_0 span covers prompt595 prefill and both held-out phases. The audit's 2.69% lower endpoint corresponds to the separate prompt595 prefill `verify_rel_l2_err` of 0.026948. For the same held-out prefill population, FP16 gave 0.1304% median output error. This approximately 21× precision benefit supports Track 67's interior FP16 path even though FP16 errors themselves experienced a slightly larger directional gain. [Audit §10.2](qfn_empirical_trained_qfn_mi50_audit.md#L868) · [Batch 20 records](qfn_batch20_outofsample_validation.json) · [Track 67 precision comparison](qfn_interior_wo_and_router_parity.md)

### A sharp two-head floor

Set $c=23/125=0.184$, $t=c^2-1$, take columns $u=(1,0)$, $v=(t,\sqrt{1-t^2})$, and feed $y=(1,1)$. Both columns have norm one, and $\|u+v\|^2=2+2t=2c^2$. Thus the signal has exactly the rounded L31 stretch despite perfectly balanced column norms. This example models cancellation, while the table describes the trained projection. [Columns](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L312) · [Signal stretch](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L316)

For independent equiprobable signs on the two heads, the cross term averages to zero. With fractional error amplitude $\epsilon$ on each head, expected output error power is $2\epsilon^2$. Reindexing and rescaling each signal and its relative error leaves the RMS output-relative error at $\epsilon/c$ for **every** $D,P$. If one instead adds fresh, equal-variance independent errors in the new coordinates, the ratio of output-relative to input-relative **squared RMS** errors is

$$
\frac{(d_1^2+d_2^2)(d_1^{-2}+d_2^{-2})}{4c^2}\ \ge\ \frac1{c^2}.
$$

Equal diagonal entries attain the bound. Consequently **5.43478×** is the sharp RMS floor in this witness and noise model. Individual rounding directions can have smaller or larger gains. On the trained model both the size and the correlations of block errors can change after packing, so the measured $s(e)$ still matters. [Independent error power](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L331) · [Monomial floor](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L340)

### Binary32 boundary

With unit weights, accumulate $(2^{24},1,-2^{24},0,\ldots,0)$ in a K32 dot under nearest-even rounding. The middle addition loses the one, producing `0x00000000`. Moving the one after the cancellation gives `0x3f800000`. Folding a gain can also change a word with **one** lane. At $w=\gamma=9227469/8388608$ and $x=3$, rounding $\gamma x$ first gives `0x406851ed` after multiplication by $w$. Rounding $w\gamma$ first gives `0x406851ec` after multiplication by $x$. Both operations represent the same real expressions. A strict 0-ULP contract requires the original rounding boundaries and accumulation policy, or a separate bitwise equivalence proof for the dispatched path. [Kernel-checked binary32 words](../MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean#L371) · [Python bit checks](../qfn_startup_gain_fold_monomial_experiments.py#L318)

## Llaminar/llaminar startup-repacker notes

1. **Build from the logical tensor.** Bind a pack to the source weight and gain, site, input-axis mapping, target format and layout version. Expand the actual head/branch gain broadcast onto the reduction dimension. Form the effective columns in higher precision before rounding once to the destination. With a quantized source, decode its stored values and scales or use a higher-precision master when available. Charge the added startup pass, storage and any second quantization.
2. **Specialize the entrance by producer.** Recognize the four-way embedding broadcast at L00 attention. Compute one normalized embedding using the reference epsilon and reduction convention. Fold branch gains and sum the four column blocks separately for down and inject. Keep $W_{\rm up}$, the learned read/write logic, and each branch's write. Use site-specific full-width gain folds at later sites and respect the Layer-1 PLE dependency. Include every consumer before removing a shared normalized buffer.
3. **Choose the K32 order jointly with the producer.** Calibrate positive magnitudes with an explicit policy for zeros, move signs into columns, and evaluate full, square-root and unfolded candidates on the same inputs. Use a stable sort on the chosen envelope and store one new-to-old map. Permute post-normalization activations, gate lanes and output columns consistently. Apply direct writes into the packed layout where possible. For sharded weights, sort within the executable shard domain or account for redistribution. The all-permutation theorem gives the unconstrained optimum.
4. **Qualify at the model boundary.** Replay held-out prefill and decode against the existing precision path on each target backend. Compare per-layer relative output error, L31 activation precision, logits, mean and tail KL divergence, and routing changes. Measure pack time and bytes separately from full-request latency. Retain the existing precision path where the repack misses the model-quality or speed budget. Track 71 supplies algebra, capture checks and synthetic operand tests. End-to-end KLD and GPU timings for these new layouts require an engine implementation. [Implementation plan](qfn_qsa_llaminar_implementation_plan.md#L778) · [Existing qualification criteria](qfn_qsa_llaminar_implementation_plan.md#L853)

## Reproduction

Run from the repository root with the cached toolchain. The final pipeline lints the complete new source through stdin.

```bash
export PATH="$HOME/.elan/bin:$PATH"
file=MLResearch/QFNStartupGainFoldAndMonomialPrecond.lean
grep -c '^theorem ' "$file"
lake env lean --trust=0 -DwarningAsError=true "$file"
{ cat "$file"; echo '#lint only docBlame'; } | lake env lean --stdin --trust=0 -DwarningAsError=true -
python3 -B -Werror qfn_startup_gain_fold_monomial_experiments.py
```

The expected count is **28 public theorems**, seven per pillar. Python 3.10+ uses only the standard library and reads both checked-in JSONs directly.
