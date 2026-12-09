# Track 67 · Interior QSA projection precision and router parity

**L31 sets the tightest interior activation budget.** On held-out C++20/math prefill, an FP16 cast before the attention output projection gave a median relative output error of **0.1304%**. Block Q8 gave **2.7583%**. Under the same transfer from projection output to router input, FP16 allows about **21.2×** more transfer for the same local flip budget. At the CUDA router itself, retaining FP32 activations reduced the observed count from **23 affected tokens to zero** with the same W16 weight traffic. FP32 PeerPush has a different cost because it doubles the payload. [Batch 20 validation data](qfn_batch20_outofsample_validation.json) · [Audit §10.2](qfn_empirical_trained_qfn_mi50_audit.md#L860) · [Audit §10.6](qfn_empirical_trained_qfn_mi50_audit.md#L922)

## Calibration population and router slope

The validation snapshot identifies Llaminar revision `3a7754d22` and research revision `b533a3b`. The held-out capture used an unsplit CPU FP32 reference on 554 prefill (PF) tokens and 31 decode (DEC) steps. The CUDA arithmetic comparison evaluates two policies on the **same 554-token, 48-layer replay**. Its “decode/MTP” label identifies the arithmetic policy. The separate 31-step sample supplies the held-out DEC slope. The data contain layer summaries, empirical Monte Carlo (MC) frequencies and audit counts. The suite recomputes statistics at these available levels of aggregation. [Validation JSON](qfn_batch20_outofsample_validation.json) · [Verification suite](../qfn_interior_wo_router_parity_experiments.py)

| Population | Tokens | Median top-10/11 gap | Near-zero density | One-layer slope | 48-layer slope | 48L MC at 1e−4 | At 1e−3 | At 1e−2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prose PF | 595 | 0.0419 | 15.71 | 3.568 | 171.2 | 1.32% | 16.0% | ≈84% |
| Held-out PF | 554 | 0.03461 | 18.7688 | 4.24414 | 203.719 | 2.03% | 20.46% | 89.41% |
| Held-out DEC | 31 | 0.03907 | 18.2796 | 3.97811 | 190.949 | 1.71% | 16.63% | 88.31% |

The prose DEC median gap was 0.0435. The density estimate is the fraction of gaps below 0.01 divided by 0.01. With isotropic relative residual perturbation $\epsilon$, the one-sided crossing model gives $c_1=\hat f_\Delta(0^+)\,\mathbb E[\sigma_{\rm gap,unit}]/\sqrt{2\pi}$. The mean unit gap scales are 0.566817 PF and 0.545507 DEC. Multiplication by 48 gives a **19.0% PF** and **11.5% DEC** increase over 171.2. Under independent equal layer hazards $p$, the token probability is $1-(1-p)^{48}\le48p$. The table uses the JSON’s empirical 48L column. At $10^{-2}$, the PF tangent $203.7\epsilon$ already exceeds one. [Prose calibration](qfn_empirical_trained_qfn_mi50_audit.md#L757) · [Held-out calibration](qfn_empirical_trained_qfn_mi50_audit.md#L863) · [Lean compounding bound](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L440)

## A. Which normalization gain belongs in a relative budget?

Hold the learned weight and gate fixed and write $G=\operatorname{diag}(\gamma)$, $r=\|y\|_2/\sqrt d$, and $N(y)=Gy/r$. For nonzero $y,e,Gy$, define $e_\perp=e-y\langle y,e\rangle/\|y\|^2$. Differentiating the normalized signal along $y+te$ gives

$$
DN_y[e]=G e_\perp/r,\qquad
\Gamma(y,e)=\frac{\|DN_y[e]\|/\|N(y)\|}{\|e\|/\|y\|}
           =\frac{\|G e_\perp\|}{\|Gy\|}\frac{\|y\|}{\|e\|}.
$$

The two occurrences of $1/r$ cancel. Under $y\mapsto cy$ with $c>0$, $N(cy)=N(y)$ and $e_\perp$ stays fixed. Thus $\Gamma$ stays fixed while the forward ratio divides by $c$. Radial error has zero derivative. With a nonzero uniform weight, orthogonal error has relative gain one. [Analytic derivative](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L60) · [Cancellation](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L69) · [Scale law](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L75) · [Radial](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L95) and [orthogonal cases](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L102)

Set $\gamma_{\rm eff}(\hat y)=\|G\hat y\|/\|\hat y\|$ and $\gamma_{\max}=\max_i|\gamma_i|$. The tangent norm is $\|e\|\sin\theta$. Bounding the diagonal map on that tangent gives $\Gamma\le(\gamma_{\max}/\gamma_{\rm eff}(\hat y))\sin\theta$. The choice $G=\operatorname{diag}(1,8)$, $y=(1,0)$, $e=(0,1)$ attains eight. It illustrates how a bounded forward normalization can stretch a relative error in a high-weight channel. [Angular bound](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L129) · [Eightfold witness](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L140)

| Held-out PF statistic | Median | Spread or tail | Population |
|---|---:|---|---|
| Forward output/input norm ratio | 79.45× | L00 26.12× to L46 271.83× | 36 GDN layer medians, 48 heads/layer |
| FP16 relative directional gain | 1.0878× | Layer medians 1.0013–1.3925× | Same 36 layers |
| Q8_0 relative directional gain | 2.0396× | Layer medians 1.1860–6.2052×, L00 p90 16.4725× | Same 36 layers |
| Exact rank-16 SVD retrieval, d0 | 1.7752× | Pooled p90 5.9675× | 247 heads at L00/08/16/24/36/44 |

The exact-SVD nonlinear replay gives 1.7764× at p50 and 5.9676× at p90. For the 146 slow heads, median relative input and output errors are **5.25%** and **14.45%**. Each median summarizes its own distribution. Multiplying the median gain by the median input error does not recover the median output. The separate six-layer median-of-layer SVD statistic is 2.183×. [GDN audit](qfn_empirical_trained_qfn_mi50_audit.md#L865) · [GDN layer and SVD summaries](qfn_batch20_outofsample_validation.json)

**Stabilizer and gate scope.** The exact scale and radial laws use zero additive stabilizer. For $r_\eta^2=\|y\|^2/d+\eta$, the projection coefficient becomes $\langle y,e\rangle/(\|y\|^2+d\eta)$. At each fixed signal the common $1/r_\eta$ still cancels from relative gain, but a radial derivative retains a fraction $d\eta/(\|y\|^2+d\eta)$ of the unprojected term. The suite checks centered differences in both models. An input-dependent gate perturbed jointly with the signal contributes its own product-rule term. Use the recorded directional measurements for the captured kernel. [Regularized derivative](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L257) · [Synthetic and replay checks](../qfn_interior_wo_router_parity_experiments.py)

## B. Singular stretch and the eight-layer crossover

In right singular coordinates of $W_O$, pad the spectrum with zeros for the input null space. Then $s(v)^2=\sum_i\sigma_i^2 v_i^2/\sum_i v_i^2$ and $c_O(y)=s(y)$. By linearity, relative output error is $(s(e)/c_O(y))\,\|e\|/\|y\|$. For equal coordinate second moments $q>0$, summing the moments gives $\mathbb E\|W_Oe\|^2=q\sum_i\sigma_i^2$ and $\mathbb E\|e\|^2=dq$. Their ratio is $\sigma_{\rm rms}^2=\|W_O\|_F^2/d$. Its square root exceeds one exactly when $\|W_O\|_F>\sqrt d$. Attenuation $c_O<\sigma_{\rm rms}$ separately assures relative RMS gain above one. This argument concerns the ratio of expected energies. A mean or median of individual norm ratios depends on the error directions. [Singular-coordinate identity](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L163) · [Isotropic energy](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L183) · [Frobenius threshold](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L205) · [Reciprocal benchmark](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L215)

All twelve rows below use held-out PF and errors injected **after the gate, before** $W_O$. The input dimension for the Frobenius calculation is 6,144. Each displayed empirical column is its own p50. [QSA `track62_qsa_wo_heldout` records](qfn_batch20_outofsample_validation.json)

| Layer | $\sigma_{\rm rms}$ | $c_O$ | Q8_0 stretch | FP16 stretch | Q8_0 relative gain | FP16 relative gain |
|---|---:|---:|---:|---:|---:|---:|
| L03 | 0.9570 | 0.8206 | 0.9557 | 1.0778 | 1.164 | 1.317 |
| L07 | 1.0019 | 0.5123 | 1.0041 | 1.1315 | 1.955 | 2.203 |
| L11 | 1.0259 | 0.4712 | 1.0371 | 1.1259 | 2.200 | 2.399 |
| L15 | 1.0643 | 0.2651 | 1.0714 | 1.1349 | 4.044 | 4.279 |
| L19 | 1.0426 | 0.3557 | 1.0613 | 1.1608 | 2.997 | 3.272 |
| L23 | 1.0396 | 0.2855 | 1.0780 | 1.1793 | 3.777 | 4.141 |
| L27 | 1.0728 | 0.2401 | 1.0835 | 1.1606 | 4.527 | 4.840 |
| L31 | 1.0966 | 0.1837 | 1.1062 | 1.1472 | 6.048 | 6.252 |
| L35 | 1.0842 | 0.3038 | 1.0956 | 1.2094 | 3.617 | 3.994 |
| L39 | 1.1003 | 0.3606 | 1.1055 | 1.2360 | 3.059 | 3.430 |
| L43 | 0.9982 | 0.2120 | 1.0063 | 1.0620 | 4.754 | 5.015 |
| L47 | 1.0237 | 0.5972 | 1.0265 | 1.0966 | 1.714 | 1.841 |

The audit summarizes interior stretch as roughly 1.00–1.11× for Q8_0 and 1.07–1.25× for FP16. Across both captures and both modes, all eight interior layers beat the unit-stretch benchmark for both formats. L03 contracts Q8_0 errors in each capture. L43 has isotropic RMS stretch 0.9982. Both measured error directions still stretch there. [Projection audit](qfn_empirical_trained_qfn_mi50_audit.md#L868) · [All-mode data](qfn_batch20_outofsample_validation.json)

| L31 population | Median $1/c_O$ | FP16 gain | Q8_0 gain | Q8_0 input error | Q8_0 output error |
|---|---:|---:|---:|---:|---:|
| Prompt595 PF | 5.301× | 6.091× | 5.848× | 0.4661% | 2.7285% |
| Prompt595 DEC (15 rows) | 4.989× | 5.794× | 5.549× | 0.4703% | 2.6370% |
| Held-out PF | 5.442× | 6.252× | 6.048× | 0.4563% | 2.7583% |
| Held-out DEC | 5.791× | 6.547× | 6.443× | 0.4485% | 2.8505% |

The **6.05–6.55×** held-out span runs from PF Q8_0 to DEC FP16. The held-out PF Q8_0 signal goes from **46.82 dB to 31.19 dB**, and DEC reaches **30.90 dB**. The audit quotes a live **2.69–2.85%** range (31.4–30.9 dB). In the JSON, prompt595 PF’s separate `verify_rel_l2_err` is 2.6948%. Its injected Q8_0 median is 2.7285%. The audit also reports a separate GGUF projection cross-check at relative L2 $1.49\times10^{-4}$. Keeping those fields distinct preserves the population and reference behind each number. [Audit §10.2](qfn_empirical_trained_qfn_mi50_audit.md#L868) · [Prompt595 and held-out projection records](qfn_batch20_outofsample_validation.json)

### Precision choice at a specified router budget

Let $E$ be the relative projection output error and $t$ the transfer from this error to effective relative router-input noise. It includes the downstream residual path and directional coupling to router gaps. The local PF budget is $203.7\,tE$. For target $p_*$, allowable input error at positive realized gain $g$ is $p_* /(203.7\,t g)$. At fixed positive transfer, format A improves on B precisely when $\epsilon_A/\epsilon_B\le g_B/g_A$. The following **illustrative 1%** target gives a router-input allowance of $4.909\times10^{-5}$. The ceilings use measured output medians directly. [Input budget](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L222) · [Format crossover](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L230) · [Exact eight-layer result](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L247)

| Held-out PF | Q8_0 output | FP16 output | Max $t$, Q8_0 | Max $t$, FP16 | Fresh FP32 cast envelope (ppm) |
|---|---:|---:|---:|---:|---:|
| L15 | 1.901% | 0.0889% | 0.002583 | 0.05520 | 0.944 |
| L19 | 1.783% | 0.0677% | 0.002754 | 0.07251 | 0.875 |
| L23 | 2.093% | 0.0857% | 0.002346 | 0.05731 | 1.369 |
| L27 | 2.563% | 0.1004% | 0.001915 | 0.04890 | 1.383 |
| L31 | 2.758% | 0.1304% | 0.001780 | 0.03765 | 1.572 |
| L35 | 2.245% | 0.0824% | 0.002187 | 0.05961 | 1.192 |
| L39 | 2.129% | 0.0713% | 0.002306 | 0.06885 | 0.899 |
| L43 | 2.296% | 0.1008% | 0.002138 | 0.04871 | 0.929 |

If a common $t$ is used for separate layer injections, L31 sets both all-eight cutoffs. A $t$ between 0.001780 and 0.03765 (rounded endpoints) calls for at least FP16 at the binding layer under this budget. Above the FP16 cutoff, retaining the existing FP32 activation contributes **zero incremental cast error**. If rounding a higher-precision source to FP32 instead, the last column gives the median of the per-row upper bounds $10^6\,2^{-24}\sigma_{\max}/c_O$ under normal-range nearest rounding. This column describes a modeled cast, and excludes accumulation and pre-existing input error. The eight cutoffs apply to median single injections. Simultaneous errors require their own transport and composition. [Empirical output medians and spectral envelopes](qfn_batch20_outofsample_validation.json) · [Formal crossover](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L247)

## C. Router operand precision and the CUDA parity gap

For integer $|m|<256$ and $-14\le e\le15$, $m2^{e-7}=(8m)2^{e-10}$ with $|8m|<2048$. This shares the exponent window and all BF16 significand bits. The suite exhausts **15,330 signed significand/exponent pairs**, including zero and redundant encodings, checks BF16 lattice membership and a real binary16 encode/decode. BF16 also has exponents outside this shared window. The weight claim concerns the audited BF16-originated `ffn_gate_inp` weights. [Shift identity](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L270) · [Encoding proof](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L278) · [CUDA weight audit](qfn_empirical_trained_qfn_mi50_audit.md#L873)

| CUDA router policy on the held-out replay | Relative logit RMS | SNR | Flipped token-layers | Tokens with any 48L flip |
|---|---:|---:|---:|---:|
| X16 × W16, decode/MTP policy | 2.299e−5 | 92.8 dB | 23 / 26,592 | 23 / 554 (4.15%) |
| X32 × W16, prefill policy | 1.29e−7 | 137.8 dB | 0 / 26,592 | 0 / 554 (0.00%) |

Keeping an FP32 activation removes its narrowing cast. Exact embedding also preserves a real dot and the result of any *matched deterministic* multiply/accumulate policy. Actual FP32 arithmetic rounds, as the X32 residual shows. Under normal, finite nearest rounding X16 introduces componentwise relative cast error at most $u_{16}=2^{-11}$. The resulting real-dot error is bounded by $u_{16}\sum_i |x_i w_i|$. If each competing logit moves by at most $\eta$, a gap exceeding $2\eta$ survives. Neither the cast bound nor aggregate logit RMS identifies which near-tied expert pairs cross. For example, inserting $2.299\times10^{-5}$ as router-input noise gives a linear score of 0.47%, while the replay gives 4.15%. The PF slope-equivalent input for the observed frequency is $2.038\times10^{-4}$. [Cast bound](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L286) · [Shared arithmetic](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L296) · [Dot sensitivity](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L304) · [Margin stability](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L316)

**CUDA decode/MTP.** Use X32 × W16 with the prefill reference’s accumulation and contraction policy. Both paths read two bytes for each fetched weight, or **0 B incremental weight DRAM** at equal fetch count. Activation traffic, instruction mix and latency still need measurement. For the P0 prefill change, audit all 11 unchecked Q2_0, IQ2_XXS, IQ2_S and shared Q8_0 contraction sites against the canonical gated path. The source attributes 0.155 nat max KL to the ROCm `DualOut<26>` incident and estimates roughly 0.00 ms for the CUDA correction. A matched CUDA KL and timing replay would establish its effect there. [Weight traffic identity](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L321) · [CUDA findings](qfn_empirical_trained_qfn_mi50_audit.md#L872) · [ROCm incident](qfn_empirical_trained_qfn_mi50_audit.md#L694)

## D. PeerPush reduction, transport and bandwidth

For already represented rank contributions $x_i$, write $S=\sum_i |x_i|$. A finite nearest addition of $a,b$ with the usual relative bound has absolute error at most $u|a+b|$. The representable candidates $a$ and $b$ also bound that error by $\min(|a|,|b|)$. Using both bounds, induction on the binary tree yields **$|\widehat s-s|\le(P-1)uS$** for any order, including a ring fold. Relative to the exact nonzero sum, multiply $(P-1)u$ by $S/|s|$. Input conversion, overflow and flush-to-zero require their own accounting. At identical topology and scale, $u_{32}=2^{-24}=u_{16}/8192$. [Tree proof](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L391) · [Precision ratio](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L422)

With transport $g_j$ to a common router-input scale, the 96-site linear perturbation is bounded by $(P-1)u\sum_j |g_j|S_j$. If this gives a relative noise allowance $\epsilon$ to which the local held-out hazard model applies, its PF 48L budget is $203.7\epsilon$. The observed FP16 `__hadd2` single-hop frequency at TP ≥ 2 was **36/554 = 6.50%**, equivalent to $\epsilon=3.190\times10^{-4}$ in that linear budget. This inversion calibrates units. Inferring the rate from machine epsilon alone would require missing transfer and margin information. The 96 boundaries are possible perturbation sites. Their errors can share a token, rank order and downstream path. [96-site bound](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L428) · [Router composition](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L440) · [PeerPush audit](qfn_empirical_trained_qfn_mi50_audit.md#L874)

| Wire format | M=1, per full-width payload | PF595, per full-width payload | Single-hop token flips |
|---|---:|---:|---|
| FP16 | 5,120 B (5 KiB) | 3,046,400 B (2.905 MiB) | 36/554 (6.50%) |
| FP32 | 10,240 B (10 KiB) | 6,092,800 B (5.811 MiB) | 0% against the same FP32 reference |

The JSON records the FP16 single-hop rate. A separately measured FP32-versus-independent-reference rate is unavailable. The byte counts use $d=2560$ and refer to one full-width message on one link. Collective topology determines how many such bytes a particular rank sends. [Payload identities](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L456) · [CUDA validation fields](qfn_batch20_outofsample_validation.json)

For a single startup $L$ and FP16 serialization $b=B/\mathrm{BW}$, widening gives $T_{32}/T_{16}=(L+2b)/(L+b)$. To stay within a fractional overhead $\delta>0$ requires $L\ge b(1-\delta)/\delta$. At **M=1**, a 1% cap requires $L\ge99b$. At **PF595**, $b$ grows 595-fold at fixed bandwidth, and serialization doubles exactly. Whole-collective time approaches 2× as serialization dominates. For 96 equal-cost, equal-exposure boundaries and $k$ upgrades, time is $96(L+b)+kb$ and the addition-error budget is $96a-k(a-a/8192)$ for an FP16 site allowance $a>0$. For target $A$, choose the smallest integer $k\in[0,96]$ satisfying $k\ge(96a-A)/(a-a/8192)$. Targets below $96a/8192$ are infeasible in this model. [Latency crossover](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L462) · [Multi-boundary frontier](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean#L471)

**CUDA and ROCm rollout.** A/B FP32 PeerPush on M=1 at the deployed TP size and rank order. Record per-hop and 48-layer token flips, p50/p99 latency, and contraction parity against the same FP32 reference. Retain the narrower prefill payload when measured wire time dominates unless its accuracy cost exceeds the chosen budget. On both backends, replay the eight interior QSA layers with post-gate Q8_0, FP16 and unchanged FP32 activations, beginning at L31. Carry each perturbation through HC to the first affected top-10/11 gap to estimate $t$ by layer and format. Preserve ROCm’s `device_fp32_contract` in new prefill specializations. Record end-to-end KL alongside router flips because a routing change can select experts with very different outputs. The snapshot supplies no conversion from a flip frequency to KL. [Rollout context](qfn_empirical_trained_qfn_mi50_audit.md#L869) · [Interior precision study request](qfn_empirical_trained_qfn_mi50_audit.md#L925)

## Reproduction

From the repository root, the following checks use the cached Lean environment and Python 3.10+ standard library. The documentation lint reads the same source via stdin. The module has **28 public theorems, seven per pillar**. [Lean module](../MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean) · [Python suite](../qfn_interior_wo_router_parity_experiments.py)

```bash
export PATH="$HOME/.elan/bin:$PATH"
module=MLResearch/QFNInteriorWOPrecisionAndRouterParity.lean
grep -c '^theorem ' "$module"
lake env lean --trust=0 -DwarningAsError=true "$module"
{ cat "$module"; echo '#lint only docBlame'; } | lake env lean --trust=0 -DwarningAsError=true --stdin -
python3 -B -Werror qfn_interior_wo_router_parity_experiments.py
```
