# Track 64 · Identity-trunk HyperConnections, L1 PLE and block-32 quantization

QFN carries four residual streams forward unchanged by the linear trunk operator. Token-dependent branch reads and writes and one full-width PLE injection at layer 1 specialize the streams. This geometry matters for quantization. In prefill, per-token INT8 gives 24.08 dB on PLE and 29.71 dB on the final normalized vector. Block-32 Q8_0 gives 41.22 and 42.13 dB. At two spiky residual sites the stored extrema imply gains of **at least 17.53 and 18.86 dB** on the respective worst INT8 tokens. [Capture and architecture](./qfn_empirical_trained_qfn_mi50_audit.md#L698) · [Numerical profile](./qfn_live_numerical_profile_q4kxl.json)

The evidence is one CPU FP32 reference run of the trained `UD-Q4_K_XL` model, with 595 prefill (PF) and 63 decode (DEC) tokens. The verification suite reads schema `qfn.live_numerical_profile.v1`, package `package_a_hyperconnections_residuals_ple`. It checks both phase records for each of the 98 state sites and 96 operators, regroups all 96 post-projection records by family, and checks the aggregates against `category_summary`. The profile contains summaries of the activations. The deterministic encode/decode experiment below uses explicitly constructed vectors. [Verification suite](../qfn_identity_hc_superchannel_experiments.py)

## Identity propagation and specialization

**Guardrail 1.** For a branch sublayer let $H$ have four rows of width 2,560, $u=w_{\rm post}$, and $v=\Delta h$. The write is $H'=H+uv^\top$. The coefficient of the old trunk is exactly $I_4$. Its entries are nonnegative, every row and column sums to one, its distance to $I_4$ is zero, and its Euclidean condition number is one. A scalar-mHC implementation substituting any $M\ne I_4$ changes the output on some input even with the branch disabled. Testing the four basis columns detects every such substitution. Other doubly stochastic operators can also have zero marginal defect, so row and column checks alone cannot certify identity. The profile records an exact zero maximum difference in its independent residual-write versus branch-output check. [Identity laws and basis test](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L40)

On any interval of ordinary writes, $H_L=H_0+\sum_{\ell<L}u_\ell v_\ell^\top$. A nonzero token replicated into four rows has rank one, and an ordinary write increases algebraic rank by at most one. For a trajectory crossing L1, the full $4\times2560$ PLE tensor is added once at its execution point. Treating it as a shared branch vector would impose an extra rank restriction. Subsequent gates and branch outputs are evaluated on the resulting trajectory. [Telescoping](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L56) · [Rank growth](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L64) · [Single-layer injection](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L387)

| State | PF mean normalized singular values | PF effective rank | DEC effective rank | PF mean off-diagonal cosine |
|---|---|---:|---:|---:|
| H0 expand | 1, 0, 0, 0 | 1.0000 | 1.0000 | 1.000 |
| L00 FFN | 1, .417, 0, 0 | 1.5194 | 1.5021 | .679 |
| Immediately before PLE | 1, .184, .018, 0 | 1.1613 | 1.1398 | .706 |
| L01 attention, after PLE | 1, .344, .127, .036 | 1.5031 | 1.2305 | .430 |
| L31 FFN | 1, .677, .579, .345 | **3.1718** | **3.1144** | .169 |
| L47 FFN | 1, .445, .182, .082 | 1.8060 | 1.7968 | .565 |
| H48, after L47 | 1, .458, .197, .089 | 1.8580 | 1.8241 | .487 |

The fourth reported singular value becomes positive across the PLE boundary. The PF effective rank peaks at L31 FFN with mean condition number 2.949. The bell shape describes the overall trajectory and includes local reversals. At L31 attention the PF cosines of $b_2$ with $b_0,b_1,b_3$ are −0.103, −0.087 and −0.120. Across both phases and both branches of the sampled L15, L23, L31 and L43 pairwise cosine matrices, these three entries stay between −0.14 and +0.07. Other sites publish mean off-diagonal cosine. [HC state and PLE records](./qfn_live_numerical_profile_q4kxl.json)

The signed effective coupling uses the channel-averaged read vector $p=\bar w_{\rm pre}$ and scalar response $a$. For $J=I_4+a u p^\top$, every vector in $\ker p^\top$ is fixed, and $Ju=(1+a p^\top u)u$. The spectral proof uses the full rank-one characteristic polynomial, so it also covers coincident eigenvalues and a possible shear. The spectral radius is $\max(1,\lvert 1+a p^\top u\rvert)$ and $\lVert J-I\rVert_F=\lvert a\rvert\lVert u\rVert_2\lVert p\rVert_2$. The PF mean site radius is 1.002635, the largest site mean is 1.07344, the mean Frobenius defect is 0.004524, and the mean of the recorded mean-matrix condition numbers is 1.004389. These statistics describe effective branch coupling. [Eigen-actions](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L77) · [Spectrum and radius](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L87) · [Frobenius defect](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L119)

## Gate approximation and step regulation

**Guardrail 2.** A 10,240-channel normalized input feeds a $10240\to320\to10240$ bottleneck with SiLU and channelwise sigmoid, followed by the factor $1/4$ on the read. A separate dynamic projection supplies four write gates $2\sigma(\cdot)$. The gate statistics below are unweighted means across the 96 sites in each phase. The read sigmoid and its logits have distinct variation measures. [Operator records and static GGUF measurements](./qfn_live_numerical_profile_q4kxl.json)

| Quantity | PF | DEC |
|---|---:|---:|
| Read-logit dynamic relative L2 | .44122 | .44160 |
| Read-sigmoid dynamic relative L2 | .25208 | .25836 |
| Write dynamic relative L2 | .27333 | .29019 |
| Sum of four write weights | 1.34491 | 1.37563 |
| Effective radius | 1.002635 | 1.002307 |
| Effective Frobenius defect | .004524 | .004227 |

For any static gate $c$, squared error over tokens equals the error at the token mean $\mu$ plus $N\lVert c-\mu\rVert^2$. The scalar proof sums coordinatewise. Every recorded site exhibits across-token variation. Replacing a dynamic gate by its optimal constant therefore incurs positive error. For a rank-$r$ weight approximation, arbitrary output directions in a space of dimension at most $r$ incur squared Frobenius loss at least $\sum_{i>r}\sigma_i^2$ in singular coordinates. Projecting onto the leading modes attains that tail. [Variance decomposition](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L163) · [Static error floor](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L171) · [Eckart–Young lower bound](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L180) · [Truncation energy](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L226)

There are 16 representative static down/up pairs. Their effective-rank ranges are **141.09–251.00 down and 81.66–181.23 up**, out of 320. The §9 prose gives an approximate lower endpoint of 109 for up. The JSON includes 108.62 at L00 attention, 105.76 at L43 FFN and 81.66 at L03 FFN. More directly, the published $\sigma_{64}$ gives a rank-16 Frobenius error floor of $\sqrt{48}\,\sigma_{64}$ in each matrix's weight units. Its minimum across the sampled matrices is 24.18 down and 47.38 up. A gate-output error magnitude for a compressed nonlinear bottleneck would also depend on token inputs and activations. [Static sample and singular values](./qfn_live_numerical_profile_q4kxl.json)

| Residual family | Sites | Raw step / read PF, DEC | Trunk-relative step PF, DEC | Read/output cosine PF, DEC | Dominant write share PF, DEC |
|---|---:|---|---|---|---|
| GDN output | 36 | .1844, .1791 | .2863, .2945 | −.0068, −.0293 | .737, .734 |
| QSA output | 12 | .2645, .2817 | .1683, .2087 | −.2026, −.1932 | .691, .691 |
| MoE FFN | 48 | .0333, .0330 | .2018, .2228 | +.0831, +.0680 | .596, .601 |

Dominant share is the site average of the largest branch-mean write weight divided by the site's mean weight sum. L31 attention has PF weights [0.61502, 0.00663, 0.00014, 0.00255]. For every off-target stream with $\lvert u_b\rvert\le\eta$, its movement is bounded by $\eta\lVert v\rVert$. MoE's mean PF write sum is 2.033, or 3.10 times attention's pooled sum. Its raw step/read ratio is 7.94 times smaller than QSA's. Trunk-relative steps are much closer. For equal relative steps the exact write **L2 norm** ratio is $\lVert u_m\rVert/\lVert u_a\rVert=(\lVert v_a\rVert/\lVert v_m\rVert)(\lVert H_m\rVert_F/\lVert H_a\rVert_F)$ with positive denominators. Gate sums and family means quantify the empirical compensation separately. [Off-target bound](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L129) · [Compensation ratio](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L156)

Writing $U=uv^\top$ gives $\lVert H+U\rVert_F^2=\lVert H\rVert_F^2+2\langle H,U\rangle_F+\lVert u\rVert^2\lVert v\rVert^2$. Strict contraction requires $\langle H,U\rangle_F<-\lVert U\rVert_F^2/2$. Equivalently, for positive norms the full-trunk cosine must be below $-\lVert U\rVert_F/(2\lVert H\rVert_F)$. QSA's negative mean **read/output** cosine establishes systematic branch anti-alignment. Certifying contraction on a token requires its full gated trunk inner product and step magnitude. [Energy identity](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L141) · [Strict contraction criterion](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L150)

## PLE seeding and persistence

PLE executes between L00 FFN and L01 attention. Its norm relative to the trunk is .48594 PF and .37482 DEC. The convolution component alone gives .47729 and .37475, and the gate component gives .03519 and .02347. The PF convolution share of the sum of component norms is 93.1%. Its norm relative to the combined PLE norm is 98.2% PF and nearly 100% DEC. Squaring the four kernel tap RMS values [.00277, .00294, .00368, .03814] puts 97.99% of kernel energy at lag zero (the current token). [PLE and static convolution records](./qfn_live_numerical_profile_q4kxl.json)

| Activation or persistence statistic | PF | DEC |
|---|---:|---:|
| PLE mean crest | 38.752 | 48.498 |
| PLE mean / maximum excess kurtosis | 1,048.53 / 2,450.78 | 1,852.77 / 2,374.04 |
| Mean energy fraction in token's top eight | .59158 | .85918 |
| Trunk adjacent-layer top-16 Jaccard | .6810 | .6576 |
| Trunk layers with channel 951 in top 16 | 35 / 48 | 36 / 48 |
| FINAL_NORM channel 2187 energy fraction | .10291 | .12111 |

The eight PF channels selected by aggregate energy map to stream/channel pairs (2,1682), (2,579), (2,36), (2,268), (1,192), (1,788), (0,728) and (1,951). The per-token top-eight energy can include different coordinates. The PLE and GDN energy lists both contain 192, 728 and 951. Trunk aggregate energy ranks 192 and 951 first and second in both phases. The top-16 layer count of 35/36 belongs specifically to **951**. Its corresponding counts are 25/28 in GDN, 37/28 in MoE and 7/8 in QSA. The capture supports seeding and recurrence on this input. Establishing causal persistence after L1 would require an ablation. [PLE, layer persistence and final norm](./qfn_live_numerical_profile_q4kxl.json)

For energy fraction $e=\sum_{i\in S}x_i^2/\sum_i x_i^2$ on $K>0$ coordinates of a nonzero vector, Cauchy–Schwarz gives $\sum_i x_i^4/(\sum_i x_i^2)^2\ge e^2/K$. Multiplying by $d$ and subtracting three gives a raw standardized fourth-moment floor. A centered vector gives the conventional excess kurtosis. At $d=10240$, $K=8$, $e=0.592$, the floor is 445.59392. Applying the bound per token and Jensen's inequality to the recorded mean fraction .59158 gives a PF **mean raw excess** floor of 444.96. Centering before computing the statistic requires using the centered energy fractions. [Fourth-moment bound](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L374) · [PLE specialization](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L402)

## Block-32 separation and the meaning of its ceiling

**Guardrail 6.** Both phases show a positive mean block-Q8 advantage at every residual site, at L1 PLE and at FINAL_NORM. Table entries are mean token SNRs, averaged across sites for residual families. FP16 residual-family means are 73.66–73.68 dB with zero overflows across the captured sublayers. BF16 gives approximately 55.6 dB. [Per-site quantization and family summaries](./qfn_live_numerical_profile_q4kxl.json)

| Tensor | Width | PF Q8 / token INT8 (dB) | PF gain (dB) | DEC Q8 / token INT8 (dB) | DEC gain (dB) |
|---|---:|---|---:|---|---:|
| GDN output | 2,560 | 44.06 / 37.06 | 7.00 | 44.10 / 37.23 | 6.87 |
| QSA output | 2,560 | 44.08 / 37.66 | 6.42 | 44.20 / 38.17 | 6.03 |
| MoE FFN | 2,560 | 44.96 / 39.68 | 5.28 | 44.95 / 39.62 | 5.33 |
| PLE | 10,240 | 41.22 / 24.08 | **17.14** | 40.83 / 22.30 | **18.53** |
| FINAL_NORM | 2,560 | 42.13 / 29.71 | 12.42 | 41.47 / 28.63 | 12.84 |

At L44 attention the PF minimum SNRs are 38.51 and 20.98 dB, and the maximum excess kurtosis is 938.644. At L26 FFN the corresponding values are 39.96 and 21.10 dB, and 819.456. At a token attaining the INT8 minimum, Q8 achieves **at least** its own site minimum, which proves the two lower bounds in the opening paragraph. The profile does not identify which tokens attain the extrema in SNR and kurtosis. [Per-site PF records](./qfn_live_numerical_profile_q4kxl.json)

For $d=GB$ lanes and $B=32$, let $M>0$ be the spike magnitude and $0\le m\le M$ the background cap. Write $h$ for the number of distinct blocks occupied by $K$ spikes. The two-scale ledger assigns cap $M$ to their $s=hB$ lanes and $m$ elsewhere. A symmetric absmax/127 grid with exact scale has half-step $A/254$ for cap $A$. Free coordinate errors in these intervals have sharp worst-case squared norm $\sum_i(A_i/254)^2$. Uniform marginal rounding errors have second moment $(A_i/127)^2/12$ by direct integration. Summing expectations requires no independence. Dividing both error powers by $d$ also gives the ratio of their MSEs. [Block ledger](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L244) · [Sharp box maximum](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L257) · [Uniform-step integral and ratio](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L265)

$$
R(d,s,M,m)=\frac{dM^2}{sM^2+(d-s)m^2}.
$$

When $K\le G$, the largest block budget permitted by $K$ spikes occurs at $s=KB$. This yields the denominator $KBM^2+(d-KB)m^2$. Collisions reduce occupancy, and smaller actual cold-block maxima reduce the ledger further. More generally $h\le\min(K,G)$. For $0<s<d$ and $m>0$, the ratio strictly increases with contrast $r=M/m$, tending to $d/s$ as $r\to\infty$. Flat positive scales give exactly 1 or 0 dB. One occupied block at width 2,560 gives $80\times$ or **19.0309 dB**. [Actual occupancy and cap bound](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L284) · [Strict monotonicity](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L301) · [Ceiling and limit](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L313) · [Flat control and specialization](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L329)

**The exact ratio describes error budgets.** A deterministic absmax quantizer pins at least one extremal lane to an endpoint when its scale is exactly representable. For a vector containing only a representable 127 and zeros, both quantizers have zero SSE. More generally, the locations within rounding cells and rounding of stored FP16 scales affect realized SNR. The JSON omits per-token block maxima, so it cannot supply a point prediction from $M/m$ for each token.

For the narrower class of actual vectors with exactly $K$ spikes of magnitude $M$, fixed occupancy $h$ and all other entries bounded by $m<M$, the **two deterministic worst cases** can also be computed for exact scales. Let $t=\min(m,M/254)$. Token scaling has maximum SSE $(d-K)t^2$, since each spike is exact and each other lane attains the bound at $t$. Block scaling has maximum SSE
$$
(hB-K)t^2+(G-h)(B-1)(m/254)^2.
$$
Each hot block pins its spikes. Each nonzero cold block pins at least one maximum to an endpoint, leaving at most $B-1$ errors. A cold block with one entry $m$ and the rest $m/254$ attains its term. Taking all hot background entries equal to $t$ attains the rest. These separate maxima generally have a different ratio from the error-box maxima. The suite builds both extremizers with dyadic scales and tests the regimes on either side of $m=M/254$. [Deterministic rounding controls](../qfn_identity_hc_superchannel_experiments.py)

Two comparisons with the capture test the model. First, for actual block maxima $A_g$, the scale-power ratio $dM^2/(B\sum_g A_g^2)$ is at most $\min(G,\mathrm{crest}^2)$ because $\sum_i x_i^2\le B\sum_g A_g^2$. The suite checks every recorded **mean** dB gap against the corresponding model envelope using Jensen's inequality and that site's mean crest. The comparisons pass in both phases. Second, the eight aggregate PLE top channels occupy eight distinct blocks in each phase. A hypothesis of eight equal token maxima in those blocks would cap the modeled gain at $10\log_{10}(320/8)=16.02$ dB. Both observed PLE mean gaps exceed that value. The unequal heights and token dependence matter when interpreting these measurements. [Profile checks and flat/spike controls](../qfn_identity_hc_superchannel_experiments.py)

## Exact-channel split and byte crossover

For a known set $S$ of $K$ positions, store their values exactly and recompute the scale on the remaining lanes. If the background is bounded by $m$, its scale ledger is $(d-K)m^2$ and the bypassed coordinates have zero error. At a background box corner the corresponding squared-error budget is attained. Starting from $h$ hot blocks, the ledger reduction is $hB(M^2-m^2)+Km^2$. The additional modeled gain over Q8 in dB is $10\log_{10}((hBM^2+(d-hB)m^2)/((d-K)m^2))$ for positive powers. FP32 capture values can be copied exactly into FP32. FP16 gives this guarantee for exactly representable values, and otherwise contributes its own rounding SSE. [Exact split and residual box](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L338) · [Savings](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L358) · [Gain composition](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L363)

The synthetic suite constructs each vector, encodes and decodes every lane, and compares each of the three squared errors to an independent rational count. Spikes have magnitude 127, one background anchor per block has magnitude $127/128$, and the remaining lanes have magnitude $127/256$ with alternating signs. Both codec scales are exactly representable as binary16. The split codec uses one recalibrated background scale. Values in the persistent positions are copied through binary16.

| Width and spike positions | Hot blocks | Codec token → block (dB) | Codec block → split (dB) | Modeled token → block / block → split (dB) |
|---|---:|---:|---:|---|
| 2,560 · 2187 | 1 | 19.150 | 22.926 | 19.010 / 23.136 |
| 2,560 · 192, 728, 951 | 3 | 14.390 | 27.686 | 14.253 / 27.896 |
| 2,560 · 192, 193, 194 | 1 | 19.444 | 22.632 | 19.010 / 23.139 |
| 10,240 · 2752, 728, 3511 | 3 | 20.392 | 21.684 | 20.252 / 21.893 |

For the first row, multiply SSE by $256^2$. The exact token, block and split results are 39,984,111, 486,323 and 2,479. Thus the extra split recovery is exactly $10\log_{10}(486323/2479)$ dB. The observed token-to-block advantage exceeds the 19.0309 dB budget ceiling on this construction. A flat-scale control with nonzero rounding error gives identical reconstruction under both grids. [Synthetic codec and independent error counts](../qfn_identity_hc_superchannel_experiments.py)

For a fixed common byte payload and pre-agreed channel IDs, the **wide-value sidecar** costs $2K$ bytes in FP16 or $4K$ in FP32. Q8 scale metadata costs $2G$ bytes. Equality occurs at $K=G$ or $2K=G$, respectively. At widths 2,560 and 10,240 the scale budgets are 160 and 640 bytes. If an implementation also stores a new two-byte background scale while retaining all byte lanes, its total incremental comparison is $2+pK$ versus $2G$, where $p$ is the wide-value byte size. If it compacts away the $K$ byte lanes, the comparison becomes $2+(p-1)K$ versus $2G$, before alignment or index metadata. [Exact sidecar crossover](../MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean#L369)

## Implications for Llaminar/llaminar

1. Preserve all four stream rows and the dynamic per-channel bottleneck in fused residual kernels. An exact fusion can reuse a computed branch vector for four weighted writes. Skipping small write weights changes the result. Instrument the off-target norm bound and compare the resulting trunk and router outputs if testing that approximation.
2. Keep the PLE injection at L1 and preserve stream/feature indexing through flattening. A per-feature sidecar at indices 192, 728 and 951 differs from selecting flat PLE positions. Capture the pre/post-PLE state spectra and verify `RESIDUAL_WRITE/block` against the branch output when changing layout or fusion.
3. Use block-32 Q8 as the reference compressed path for residuals, PLE and FINAL_NORM. Prototype fixed-ID splits for the recurring trunk channels and a separate 2187 split for FINAL_NORM. Measure missed spikes on held-out prompts, paired token SNR, FP16 sidecar rounding, router top-10 agreement, and end-to-end logits. Measure dequantization latency and actual bytes including packing and scales before choosing the layout.

## Reproduction

Run from the repository root with the cached Lean toolchain. The stdin invocation adds the documentation lint to the checked source in memory.

```bash
export PATH="$HOME/.elan/bin:$PATH"
module=MLResearch/QFNIdentityTrunkHCAndSuperChannelQuant.lean
grep -c '^theorem ' "$module"
lake env lean --trust=0 -DwarningAsError=true "$module"
{ cat "$module"; echo '#lint only docBlame'; } | lake env lean --trust=0 -DwarningAsError=true --stdin -
python3 -B -Werror qfn_identity_hc_superchannel_experiments.py
```

The module has 28 public theorems, seven per pillar. The Python suite uses only the standard library and the checked-in profile.
