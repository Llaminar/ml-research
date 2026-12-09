# Track 62 · Router flips, pre-router amplification and precision allocation

On four MI50 GPUs, replacing separate FP32 `mul+add` with `fmaf` in `DualOut<26>` introduced a one-ULP difference. All 64 checked greedy tokens still matched on the audited `UD-IQ4_XS` run. The maximum KL divergence nevertheless reached **0.155 nats** and the maximum absolute logit difference reached **1.641**. On `UD-IQ1_S`, generation entered a repeating `<|im_start|>` loop. Restoring the specified separate multiply and add returned zero mean KL, maximum KL and maximum logit difference across 16 rows and 3.97 million logits. KL measures divergence in nats. A value of 0.155 does not specify a 15.5% event probability. [Hardware audit §8.5](qfn_empirical_trained_qfn_mi50_audit.md#L688)

The independent numerical capture used the trained `UD-Q4_K_XL` model, an unsplit CPU FP32 reference, 595 prefill tokens (PF) and 63 decode tokens (DEC). Each token traversed 48 routers, each selecting 10 of 512 routed experts. The terminal projection produced 64 predictions over 248,320 tokens. The flip experiment observed a routing change on **1.31828% PF / 1.33929% DEC** of trials at relative input error $10^{-4}$, rising to **16.0058% / 15.3522%** at $10^{-3}$. These measurements motivate a tighter error budget before routing. The capture does not contain the MI50 inputs from the rounding incident. [Profile, schema `qfn.live_numerical_profile.v1`](qfn_live_numerical_profile_q4kxl.json) · [Numerical audit §§9.3–9.4](qfn_empirical_trained_qfn_mi50_audit.md#L753)

## 1. From one margin to 48 decisions

Let $S$ be the original top-$k$ set and $z_i=w_i^\top x$. An outsider $a$ strictly overtakes an insider $b$ under displacement $v$ exactly when

$$ (w_a-w_b)^\top v > \Delta_{ba},\qquad \Delta_{ba}=z_b-z_a. $$

Any such crossing invalidates $S$. Conversely, on tie-free post-perturbation scores, changing the set requires at least one such crossing. Equality reaches a tie and selection then depends on the implementation's tie rule. Checking only the original tenth and eleventh rows gives one crossing mechanism. A differently oriented perturbation can promote another outsider.

Across the 48 static routers, stable rank ranges from 2.118 to 5.146 with median 3.126. Median maximum pair cosine is 0.963915. The median across layers of the *smallest* row distance is 0.271806, against 1.01679 for the within-layer median distance. The auxiliary MTP router at block 48 has stable rank 2.80436 and condition number 173.573. It is excluded from the 48-layer cascade. Row distances determine directional gap sensitivity. The live gaps supply the separate evidence about proximity to a dispatch boundary. [Package B, static weights and router summaries](qfn_live_numerical_profile_q4kxl.json)

| Top-10/11 boundary statistic | PF | DEC |
|---|---:|---:|
| Token-layers | 28,560 | 3,024 |
| Minimum gap | 0.00000122846 | 0.0000270864 |
| p01 / p10 | 0.000639 / 0.006263 | 0.000622 / 0.006317 |
| p50 / p90 | 0.041943 / 0.144151 | 0.043451 / 0.154546 |
| Fraction below 0.0001 | 0.129552% | 0.165344% |
| Fraction below 0.001 | 1.61064% | 1.52116% |
| Fraction below 0.01 | 15.7073% | 15.6415% |
| Fraction below 0.1 | 80.4692% | 79.1997% |

For relative perturbation scale $\epsilon$, isotropic noise with coordinate variance $\epsilon^2\|x\|^2/d$ gives the boundary pair a unit-scale standard deviation $\sigma=\|w_a-w_b\|\|x\|/\sqrt d$. Under a signed normal gap model, $Z\sim N(0,\sigma^2)$, only the positive part $Z_+$ can overturn a positive gap. Its mean follows by integrating $z\exp(-z^2/(2\sigma^2))/(\sigma\sqrt{2\pi})$ from zero to infinity, giving $\sigma/\sqrt{2\pi}$. The factor of one half relative to the folded normal mean matters here.

With an independent margin CDF $F$, the pair crossing probability is $E[F(\epsilon Z_+)]$ for continuous gaps. If $F(t)$ lies between $f_-t$ and $f_+t$ on the modeled range, the integral lies between the corresponding slopes times $\epsilon E[Z_+]$, with the integrated slack specified in Lean. For example, if the bracket is known only up to $t_0$, a valid common pointwise slack past $t_0$ is $1+f_- t$ for nonnegative slopes. At zero slack and equal slopes the envelope is exact. A globally linear, increasing probability CDF on an unbounded positive axis is impossible. For token-dependent scales the leading coefficient uses the conditional density at zero times the corresponding conditional gap scale. Replacing that expectation by a product of pooled summaries is a calibration assumption.

The PF ratios $F(0.01)/0.01$ and $F(0.001)/0.001$ are 15.7073 and 16.1064. These finite-bin estimates support an approximately flat near-zero density. Using the displayed 15.707 and 0.5693 gives $c_1=3.5673399$ and $48c_1=171.23232$. The profile separately records 3.5676 and 171.24. Lean encloses the coefficient from displayed inputs in $(3.56,3.58)$ and its 48-fold slope in $(171,171.4)$. The tables below use the recorded $c_1=3.5676$, for which $48c_1=171.2448$.

For independent equal per-layer hazards $p\in[0,1]$, the at-least-one-flip probability is $C_L(p)=1-(1-p)^L$. The exact sandwich is

$$ Lp-\tbinom L2 p^2\ \le C_L(p)\le Lp. $$

The first two coefficients agree with the binomial expansion. For distinct independent rates $p_\ell$, the product is $1-\prod_\ell(1-p_\ell)$ and the second-order subtraction is $\sum_{i<j}p_i p_j$. For jointly measured trials with arbitrary dependence, the individual marginals give the bounds $\max p_\ell\le P(\mathrm{any})\le\min(1,\sum p_\ell)$.

| Relative ε | Equal-hazard sandwich, % | Equal-hazard curve, % | Layer-specific independent PF / DEC, % | Joint MC PF / DEC, % |
|---:|---:|---:|---:|---:|
| 1.1920929e-07 | 0.002041377–0.002041397 | 0.002041377 | 0 / 0 | 0 / 0 |
| 1e-06 | 0.01712304–0.01712448 | 0.01712304 | 0.00262605 / 0 | 0.00262605 / 0 |
| 1e-05 | 0.1711012–0.1712448 | 0.1711013 | 0.146994 / 0 | 0.147059 / 0 |
| 0.0001 | 1.698091–1.712448 | 1.698169 | 1.32296 / 1.33288 | 1.31828 / 1.33929 |
| 0.001 | 15.68879–17.12448 | 15.76427 | 16.1536 / 16.0779 | 16.0058 / 15.3522 |
| 0.01 | 27.67556–171.2448 | 82.5135 | 83.9814 / 83.9963 | 83.4821 / 85.6647 |

The suite reconstructs both independent products, using the 48 MC marginals and the 48 analytical marginals in each mode. It tests the model sandwich and compares each observed joint rate to it. At $10^{-4}$ the observed values lie below the modeled lower bound in both modes. At $10^{-3}$ DEC also lies below it. The audit describes 1.83 million correlated Monte Carlo trials. Differences can arise from the constant-density approximation, unequal rates, finite samples and dependence. At the binary32 unit scale the capture recorded zero MC events, while the fitted curve gives roughly $2.04\times10^{-5}$ probability. One ULP of a kernel result has no fixed conversion to relative perturbation of an entire router input.

## 2. Terminal projection and the meaning of a 100–500× separation

For the winning token and its runner-up, let $\Delta$ be their logit difference, $h$ the terminal hidden vector and $u$ the difference of their weight rows. The minimum relative displacement to their tie is $r_{\rm adv}=\Delta/(\|u\|\|h\|)$. Cauchy–Schwarz proves necessity and a displacement parallel to $u$ attains equality with the appropriate sign. The isotropic one-standard-deviation scale is $\tau=\sqrt{2560}\,r_{\rm adv}$. The suite reconstructs both quantities from the row distance, hidden norm and gap at **each of the 64 steps**.

| Quantity on 64 predictions | Minimum | p10 | Median | p90 | Maximum |
|---|---:|---:|---:|---:|---:|
| Top-1/2 logit gap | 0.097039 | 0.399064 | 2.65895 | 14.3055 | 19.9264 |
| Relative adversarial pair radius | 0.000574 | 0.002276 | 0.015889 | 0.116487 | 0.242935 |
| Relative isotropic pair scale τ | 0.029030 | 0.115182 | 0.803939 | 5.89381 | 12.2917 |

A sensitivity ratio needs a router reference scale. This report uses the 50% at-least-one-flip radius $r_{50}=(1-2^{-1/48})/3.5676=0.0040186123$. Lean proves existence of a half-risk root in the valid probability range and encloses it strictly between 0.004 and 0.0041. The exact test for the 100–500 band is $100\,r_{50}\sigma_{\rm head}\le\Delta\le500\,r_{50}\sigma_{\rm head}$, where $\sigma_{\rm head}=\|u\|\|h\|/\sqrt d$. For the published median, Lean proves $196 < \tau/r_{50} < 201$. The computed median is **200.05×**, with **20/64** individual steps in the band and extremes of **7.22×** and **3058.69×**.

These are characteristic scales for two different events. A one-sigma Gaussian pair crossing has probability 0.158655, while the selected cascade radius has probability 0.5. Matching the cascade to 0.158655 instead gives a radius of 0.0010070 and a median ratio of about 798×. The data therefore support a precisely qualified 100–500× comparison, with neither a universal per-step band nor a constant ratio of flip probabilities. Other vocabulary challengers can have a larger row distance than the runner-up. Section 4 gives a separate certificate covering all of them.

## 3. Where pre-router errors grow

**GDN retrieval.** For a fixed gate and scale map $G$, write $N(y)=G(\sqrt d\,y/\sqrt D)$ with $D=\|y\|^2+d\eta>0$, $\eta\ge0$, and $r=\sqrt{D/d}$. In direction $v$,

$$ DN_y[v]=G\!\left(r^{-1}\left[v-y\frac{\langle y,v\rangle}{D}\right]\right),\qquad
\|DN_y[v]\|\le\frac{\|G\|}{r}\|v\|. $$

The bracket contracts the radial component and preserves the tangential component. For a fixed diagonal gain, $\|G\|=\gamma_{\max}$ using absolute gated channel scales. This is an **absolute directional gain**. To express an output-relative error per unit input-relative error, multiply it by $\|y\|/\|N(y)\|$ when both norms are positive. A varying gate contributes its own derivative. A finite-displacement certificate requires a bound along the segment, or a separate remainder estimate.

The table gives the profile's *forward* `gated_rms_norm_gain` medians across tokens for every GDN layer. Their median across 36 layers is 49.9667 PF and 51.14715 DEC. L00 and L46 differ by over a factor of 33 in PF. These forward ratios identify where to measure a retrieval-error Jacobian. They do not by themselves bound that Jacobian. [Package C, `gdn_per_layer`](qfn_live_numerical_profile_q4kxl.json)

| GDN | PF / DEC gain | GDN | PF / DEC gain | GDN | PF / DEC gain |
|---|---:|---|---:|---|---:|
| L00 | 6.11 / 4.98 | L16 | 50.73 / 55.82 | L32 | 39.59 / 41.91 |
| L01 | 49.03 / 54.20 | L17 | 57.53 / 57.25 | L33 | 37.49 / 38.77 |
| L02 | 68.01 / 75.02 | L18 | 49.80 / 48.70 | L34 | 38.05 / 43.30 |
| L04 | 51.70 / 52.16 | L20 | 62.20 / 60.95 | L36 | 84.53 / 95.54 |
| L05 | 41.25 / 43.67 | L21 | 34.16 / 27.95 | L37 | 43.20 / 40.45 |
| L06 | 53.73 / 50.14 | L22 | 7.54 / 7.82 | L38 | 7.65 / 8.41 |
| L08 | 9.84 / 10.70 | L24 | 9.21 / 9.40 | L40 | 11.78 / 11.07 |
| L09 | 70.16 / 78.27 | L25 | 45.56 / 49.09 | L41 | 18.61 / 15.91 |
| L10 | 65.19 / 70.09 | L26 | 50.13 / 54.04 | L42 | 50.35 / 55.13 |
| L12 | 77.03 / 77.16 | L28 | 63.48 / 66.06 | L44 | 43.22 / 46.09 |
| L13 | 54.10 / 56.79 | L29 | 31.96 / 33.08 | L45 | 176.10 / 166.77 |
| L14 | 85.73 / 88.02 | L30 | 64.32 / 64.33 | L46 | 205.32 / 201.60 |

**QSA output projection.** Write $c_O=\|W_Oy\|/\|y\|$ for signal stretch and $s=\|W_O e\|/\|e\|$ for error stretch. The output-relative error divided by the input-relative error is exactly $s/c_O$. At L31, $c_O=0.188699$ for the PF median. An error with $s=1$ therefore has a relative gain of 5.2994. With the audit's rounded $c_O=0.189$, the exact factor is $1000/189\approx5.2910$. Lean realizes this with a coordinate projection, a unit signal $(0.189,\sqrt{1-0.189^2})$ and a unit error on the retained axis. An error in the kernel has zero gain. A general worst-direction bound uses $\|W_O\|/c_O$.

| QSA | PF signal stretch | DEC signal stretch | PF gain for s = 1 | QSA | PF signal stretch | DEC signal stretch | PF gain for s = 1 |
|---|---:|---:|---:|---|---:|---:|---:|
| L03 | 0.770084 | 0.770795 | 1.299 | L27 | 0.240274 | 0.254659 | 4.162 |
| L07 | 0.498262 | 0.516241 | 2.007 | L31 | 0.188699 | 0.194982 | 5.299 |
| L11 | 0.446201 | 0.471759 | 2.241 | L35 | 0.324441 | 0.328700 | 3.082 |
| L15 | 0.258098 | 0.268511 | 3.874 | L39 | 0.374747 | 0.355762 | 2.668 |
| L19 | 0.364408 | 0.354453 | 2.744 | L43 | 0.221894 | 0.210469 | 4.507 |
| L23 | 0.296997 | 0.293864 | 3.367 | L47 | 0.708568 | 0.682486 | 1.411 |

The often-quoted 63–81% norm loss describes much of the interior. L07 and L11 retain roughly half and L39 retains 0.375. The profile's RMS and L2 stretches differ by the expected $\sqrt{6144/2560}$ dimensional factor at all 12 layers. None of these along-signal measurements establishes a norm-preserving projection.

**Routed experts.** For a fixed dispatch set and pairwise orthogonal expert outputs, the cross terms vanish exactly,

$$ \left\|\sum_i w_i y_i\right\|^2=\sum_i w_i^2\|y_i\|^2. $$

For equal output norms and nonnegative weights summing to one, the signal cancellation ratio is $\|w\|_2$. A common additive error of the same relative size on every expert adds coherently and has relative gain $1/\|w\|_2$. For centered random errors with vanishing cross moments and matched per-expert RMS scales, the RMS gain is one. This follows by applying the same Hilbert-space identity to random vectors with inner product $E\langle e_i,e_j\rangle$. The suite independently enumerates all 1,024 sign patterns for an unequal-weight ten-expert fixture. Unequal expert norms change the orthogonal reference to $\sqrt{\sum w_i^2\|y_i\|^2}/\sum w_i\|y_i\|$.

| Sampled layer | Mean pair cosine PF / DEC | Median cancellation PF / DEC | PF reciprocal |
|---|---:|---:|---:|
| L00 | 0.16218 / 0.18604 | 0.69097 / 0.69221 | 1.447 |
| L03 | 0.03324 / 0.03765 | 0.42972 / 0.42004 | 2.327 |
| L08 | 0.03338 / 0.04258 | 0.40493 / 0.42755 | 2.470 |
| L15 | 0.02919 / 0.02888 | 0.46107 / 0.41330 | 2.169 |
| L23 | 0.01773 / 0.01433 | 0.41570 / 0.37561 | 2.406 |
| L31 | 0.02595 / 0.02199 | 0.45793 / 0.38778 | 2.184 |
| L40 | 0.01823 / 0.02002 | 0.41554 / 0.40352 | 2.406 |
| L47 | 0.09689 / 0.09597 | 0.48120 / 0.50601 | 2.078 |

On the six sampled body layers, mean pair cosines range from 0.01433 to 0.04258 across modes. The reciprocal of the median of the six PF cancellation medians is 2.3657. L00 and L47 have greater alignment and separate shared-expert contributions. Exact orthogonality is a comparison model. Small mean pair cosine alone cannot bound every cross term.

The audit reports an independent-weight benchmark $\sqrt{\sum w_i^2}\approx0.37$. The JSON supplies summaries of the largest weight $w_1$ and top-three mass $t$, but omits the ten individual weights per sampled token. For normalized nonnegative weights, groupwise Cauchy–Schwarz and Jensen give
$\sqrt{(Ew_1)^2+(Et-Ew_1)^2/2+(1-Et)^2/7}\le E\|w\|_2\le\sqrt{Ew_1}$.
The pooled intervals are **[0.34767, 0.46556] PF** and **[0.34653, 0.46229] DEC**. All six sampled body layers also bracket 0.37 separately in both modes. The L00 PF lower bound is already 0.37905. The exact per-layer value cannot be reconstructed from these aggregates. [Expert decomposition in §9.3](qfn_empirical_trained_qfn_mi50_audit.md#L776) · [Package B, eight-layer sample and weight concentration](qfn_live_numerical_profile_q4kxl.json)

## 4. Allocating precision in `Llaminar/llaminar`

For a fixed reference path, propagate each local error to the same downstream norm and divide by the same positive reference scale. If its contribution has norm at most $A_\ell\epsilon_\ell$, the triangle inequality gives a deterministic allocation rule,

$$ \left\|\sum_\ell e_\ell\right\|\le\sum_\ell A_\ell\epsilon_\ell\le\epsilon_{\rm target}. $$

For positive cost scales $s_\ell$, the ledger is at most
$\sqrt{\sum(A_\ell/s_\ell)^2}\sqrt{\sum(s_\ell\epsilon_\ell)^2}$. Alternatively, assign nonnegative shares summing to at most one and enforce $\epsilon_\ell\le\mathrm{share}_\ell\,\epsilon_{\rm target}/A_\ell$ at each positive-gain site. Serial gains multiply. Parallel source contributions add. GDN and QSA occupy **different** layers, and the routed mixture of a layer occurs **after** its router. Multiplying 49.97, 5.29 and 2.4 blindly across all routers would ignore both topology and units. A path traversing several such operators requires the intervening output projections, residual additions, HC reads/writes, gates and their reference-scale conversions.

As an allocation example, choose a 1% modeled cascade-risk ceiling. The linear upper bound gives a sufficient common router-input target $0.01/171.2448=5.83959\times10^{-5}$. Use four equal shares and the following **illustrative** transfer factors for four contributions to that target. In particular, the GDN row assumes its forward gain also bounds error in the common reference units, the QSA row assumes $s\le1$, and the expert row models common bias. Each assumption requires validation at the intended router. If layers have different input budgets, sum the per-layer hazards directly.

| Contribution to a later router | Calibration factor | Local cap for a quarter share |
|---|---:|---:|
| GDN retrieval before gated normalization | 49.9667 | 2.922e−7 |
| QSA attention/V error before L31 output projection | 5.2994 | 2.755e−6 |
| Common bias in body routed outputs | 2.3657 | 6.171e−6 |
| Error already expressed at the router input | 1 | 1.460e−5 |

**Measured precision.** These are mean dB values from the post-projection families. The suite averages the individual layers and checks the recorded category summaries. The terminal measurements apply to the input of the LMHead. [Package A, category summaries and final norm](qfn_live_numerical_profile_q4kxl.json)

| Tensor family | FP16 PF / DEC | BF16 PF / DEC | Q8_0 PF / DEC | Q8_0 PF minimum |
|---|---:|---:|---:|---:|
| GDN output, 36 layers | 73.67 / 73.67 | 55.61 / 55.61 | 44.06 / 44.10 | 38.51 |
| QSA output, 12 layers | 73.68 / 73.67 | 55.62 / 55.62 | 44.08 / 44.20 | 40.97 |
| MoE output, 48 layers | 73.67 / 73.66 | 55.61 / 55.61 | 44.96 / 44.95 | 39.96 |
| Final norm | 73.66 / 73.75 | 55.67 / 55.61 | 42.13 / 41.47 | 38.29 |

**Risk at a specified cap.** Convert nominal SNR with $\epsilon=10^{-\mathrm{dB}/20}$. The router column evaluates the independent equal-hazard model with the effective error already at the router. The Lean upper bounds round the nominal errors upward. For the terminal top-two pair, Markov's inequality on squared gap noise gives $P(\mathrm{cross})\le(\epsilon/\tau)^2$ under the prescribed second moment. The last column uses a direction-independent test against every vocabulary row. It requires an actual hidden-error norm cap and fixed LMHead weights. None of the deterministic caps follows from a mean dB measurement.

| Format and dB | Nominal relative ε | Rounded cap | Modeled router risk | Lean router upper bound | Lean terminal pair upper bound | Whole-vocabulary winners certified at cap |
|---|---:|---:|---:|---:|---:|---:|
| FP16, 73.7 | 0.00020654 | 0.000208 | 3.4763% | 3.57% | 0.0052% | 63/64 |
| BF16, 55.6 | 0.00165959 | 0.00167 | 24.8016% | 28.6% | 0.332% | 52/64 |
| Q8_0, 45 | 0.00562341 | 0.00631 | 62.1966% | 66.6% | 4.74% | 31/64 |
| Q8_0, 44 | 0.00630957 | 0.00631 | 66.4733% | 66.6% | 4.74% | 31/64 |

For that last column, every logit error is at most $R\epsilon\|h\|$ with maximum row norm $R=1.41416$. The all-row certificate is $2R\epsilon\|h\|<\Delta_{12}$. The suite rounds the computed radii down by a further 0.01% for profile serialization. The smallest is 0.000171324. At the indicated caps, the uniformly weighted observed steps thus have worst-case greedy-change fractions bounded by **1/64, 12/64 and 33/64**, respectively. Uncertified steps can still retain their greedy token. Terminal Q8_0 averaged only 41.47 dB on decode. Applying the 44 dB row there requires measuring the actual error.

For a stage-level example, apply the illustrative L31 transfer factor to a nominal FP16 source error. The effective relative error becomes 0.00109454. If every router saw that scale, the modeled 48-layer risk would be 17.12%. A single L31 QSA injection reaches at most 17 routers including its own. Assuming the same effective scale at each remaining router gives 6.43%. The suite prints the corresponding stage scenarios for BF16 and Q8_0 and identifies effective errors beyond the largest measured MC scale of 0.01.

### Implementation recommendations

1. Preserve the audited `device_fp32_contract` separate multiply/add semantics in `DualOut<26>` and paths requiring reference-equivalent routing. Verify selected expert IDs, full-row logit differences and KL before accepting a fused or reordered kernel. A fast path can preserve a greedy token while changing the probability row.
2. Budget retrieval/state compression before `GATED_RMS_NORM` by layer and direction. Measure perturbation transfer through the gate, output projection and HC read into the *next affected* router. Give late high-gain sites and interior QSA layers tighter caps. Keep FP32 reference arithmetic where an alternative exceeds the measured cap.
3. For routed expert quantization, measure coherent block bias separately from noise power. Compare body and bookend layers separately, include the shared branch, and rerun dispatch after perturbation. Fixed-set Pythagoras describes only the part of the path before a membership change.
4. At the terminal projection, apply the all-row gap certificate for deterministic greedy preservation and test full KL for probability fidelity. A wider terminal margin can allow a looser local budget. Weight quantization also changes the operator and requires its own logit-error term.

## 5. A reproducible single-ULP witness

The constructed fixture uses binary32 round-to-nearest, ties-to-even. Let $u=2^{-23}$, $a=b=1+u$, $c=u/2$. The exact product is $1+2u+u^2$. Separate evaluation first rounds it to $1+2u$, then rounds the midpoint after adding $c$ back to the even significand. The fused result lies $u^2$ above that midpoint and rounds up. The bit patterns are **`0x3f800002`** and **`0x3f800003`**.

Give nine experts logit 2, expert 9 logit $5u$, expert 10 logit $2(x-1)$, and the other 501 experts logit −1. The competing score moves from $4u$ to $6u$, replacing expert 9 with expert 10. Assign the two dispatches output rows $(0,-\log 2)$ and $(0,-\log 2-300)$. Both greedily choose token zero. The reference distribution is $(2/3,1/3)$, and its KL to the changed row is **99.5945349 nats**. Increasing the suppression makes KL arbitrarily large. The Python computation uses exact rational midpoint comparisons and independently evaluates the KL from log-softmax probabilities. The fixture demonstrates a mechanism. Its logits and KL were constructed independently of the observed MI50 values.

A finite greedy trace also leaves later conditional predictions unconstrained. The Lean construction gives deterministic streams that agree for 64 steps, after which one alternates and the other emits the same absorbing ID forever. This is an existence result. It does not predict the time or the token of a loop in a trained model.

## 6. Exact theorem inventory

Each link targets the declaration in the verified source. The four groups contain seven public theorems each.

| Pillar | Public theorem | Checked claim | Source |
|---|---|---|---|
| A1 | `pair_crossing` | Strict pair overtaking iff the directional advantage exceeds the original deficit. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L37) |
| A2 | `topk_flip_iff` | Loss of weak selected-set order iff an outsider strictly crosses an insider. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L44) |
| A3 | `positive_gap_envelope` | CDF envelope integrated against a signed gap law with specified positive-part moment and tail slack. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L54) |
| A4 | `compound_sandwich` | Quadratic lower and linear upper bounds for equal independent hazards at arbitrary depth. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L70) |
| A5 | `qfn_slope_bounds` | Rational enclosures for the PF slope and its 48-fold multiple from displayed inputs. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L98) |
| A6 | `softmax_kl_lower` | Lower bound on directed softmax KL as the runner-up logit falls. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L122) |
| A7 | `one_ulp_top_ten` | Nearest-even fused and split results, exact top-ten membership, unchanged greedy ID and KL above 99. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L144) |
| B1 | `pair_tie_radius` | Minimum norm to reach a pair tie, including an attaining direction. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L176) |
| B2 | `one_sigma_radius` | One-sigma isotropic threshold equals √d times the adversarial relative radius. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L188) |
| B3 | `vocabulary_stability` | Half-gap uniform logit budget protects the winner against every vocabulary challenger. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L194) |
| B4 | `router_half_risk` | Existence and rational bracket for the 50% cascade-risk radius. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L201) |
| B5 | `sensitivity_band_iff` | Exact two-sided margin test for a terminal-to-router radius ratio in [100, 500]. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L225) |
| B6 | `qfn_threshold_separation` | Median ratio between 196 and 201, with minimum and maximum outside the proposed band. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L232) |
| B7 | `pair_tail_budget` | Finite-ensemble second-moment bound on terminal pair crossing mass. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L242) |
| C1 | `rms_directional_derivative` | Actual directional derivative of regularized RMS normalization. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L257) |
| C2 | `rms_directional_bound` | Fixed-gate directional Jacobian bound in absolute and relative units. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L277) |
| C3 | `projection_relative_gain` | Exact ratio of relative errors through a linear output projection. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L301) |
| C4 | `qsa_projection_witness` | Euclidean coordinate-projection witness with relative gain 1000/189. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L310) |
| C5 | `orthogonal_expert_energy` | Weighted Pythagorean identity for pairwise orthogonal experts. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L334) |
| C6 | `expert_bias_vs_noise` | Reciprocal weight-norm gain for common bias and unit gain for orthogonal noise. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L350) |
| C7 | `path_gain_chain` | Composition of three serial error-transfer inequalities. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L369) |
| D1 | `propagated_error_budget` | Triangle inequality converts a weighted ledger into a propagated error guarantee. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L381) |
| D2 | `weighted_quadratic_budget` | Weighted Cauchy–Schwarz budget with arbitrary positive cost scales. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L386) |
| D3 | `linear_budget_split` | Inverse-gain share allocation suffices for a common error target. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L396) |
| D4 | `fp16_risk` | Conditional FP16 bounds for the 48-router curve and terminal pair risk. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L419) |
| D5 | `bf16_risk` | Conditional BF16 bounds for the 48-router curve and terminal pair risk. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L426) |
| D6 | `q8_risk` | Conditional Q8 bounds using the exact compound and terminal pair second moment. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L434) |
| D7 | `finite_greedy_obstruction` | Arbitrarily large same-greedy KL and 64 matching IDs before one stream enters an absorbing suffix. | [QFNRouterCascadeAndAmplificationBudget.lean](../MLResearch/QFNRouterCascadeAndAmplificationBudget.lean#L444) |

## Reproduction

Run these commands from the repository root. The lint check sends the complete module and both documentation checks through standard input so the current module's declarations are in scope.

```bash
export PATH="$HOME/.elan/bin:$PATH"
lake env lean --trust=0 -DwarningAsError=true MLResearch/QFNRouterCascadeAndAmplificationBudget.lean
{ cat MLResearch/QFNRouterCascadeAndAmplificationBudget.lean; printf '\n#lint only docBlame\n#lint only docBlameThm\n'; } | lake env lean --stdin --trust=0 -DwarningAsError=true
grep -c '^theorem ' MLResearch/QFNRouterCascadeAndAmplificationBudget.lean
python3 -B -Werror qfn_router_cascade_amplification_experiments.py
```

The count is **28**. The deterministic verifier reads the repository JSON directly and uses only the Python 3.10+ standard library. It reconstructs statistics and products from the serialized capture. Full raw vocabulary rows, expert weight vectors and original Monte Carlo draws are outside that dataset. [Verification suite](../qfn_router_cascade_amplification_experiments.py)
