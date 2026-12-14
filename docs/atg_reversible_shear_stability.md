# Chord v2 · Reversible shear stability

[Lean proofs](../MLResearch/ATGReversibleShearStability.lean) · [Numerical checks](../atg_reversible_shear_stability_experiments.py) · Track 109, Batch 32

The namespace `MLResearch.ATGReversibleShearStability` implements the `ShearReplay` proposal in §8 of the Chord v2 report. Its 36 public theorems separate exact identities, conditional replay bounds, and a shared-label test. Throughout, controls are fixed. Shear $i$ takes boundary $i$ to $i+1$ for $0\le i<M=2L$. The report numbers this shear $i+1$. The function `err` uses the Euclidean direct sum of the streams via `WithLp 2`.

## Reversible dynamics and conditioning (report §§2.4–2.5)

A layer computes $u'=u+\alpha F(v)$ followed by $v'=v+\alpha G(u')$. Inversion first subtracts $\alpha G(u')$, then evaluates $F$ at the recovered $v$.

| Lean result | Interpretation |
|---|---|
| `shear_inverses`, `layer_inverses`, `stack_inversion` | Negating the step undoes each shear. Reversing their order inverts a layer and any finite stack in both directions, even for nonlinear branches. |
| `layer_differential`, `adjoint_coupling` | The chain rule uses $A=DF(v)$ and $B=DG(u')$. Transposing the two updates gives $p=p'+\alpha B^\top q'$ and $q=q'+\alpha A^\top p$ in the direct-sum pairing. |
| `volume_preservation`, `jacobian_inverses` | The two finite block-triangular Jacobians and their product have determinant one. Each shear matrix inverts by changing the sign of $\alpha$. |
| `shear_lipschitz`, `stack_lipschitz` | For either sign and either stream the gain is at most $a_i=1+s_i$, where $s_i=\lvert\alpha_i\rvert K_i$. Both composition orders have gain at most $A_*=\prod_i a_i$. |
| `growth_exp`, `depth_conditioning` | $A_*\le\exp(\sum_i s_i)$. When $L\ge1$ and $s_i\le\eta/L$, the gain is at most $e^{2\eta}$ and the forward–inverse condition bound is $e^{4\eta}$. |
| `sqrt_scaling_unbounded` | For $c>0$, Bernoulli's inequality gives $(1+c/\sqrt L)^{2L}\ge1+2c\sqrt L$ for $L>0$. The product certificate diverges. Particular trained maps may have smaller gains. |

The private lemmas `err_swap` and `growth_cap` justify exchanging the streams and applying a common cap to the exponential bound.

## Backward replay (report §2.5, equation 4)

Let $e_i$ measure replay error relative to the cached floating trajectory. In `rounded` the perturbation lies entirely in the updated stream. `reverse_step` shows why the forward residual passes through the inverse once. The conditioning stream is unchanged, so for $r_i=r_i^++r_i^-$ the local inequality and its expansion by `reverse_error_sum` are

$$
e_i\le a_i e_{i+1}+r_i,\qquad
e_0\le A_*e_M+\sum_{i=0}^{M-1}r_i\prod_{j<i}a_j.
$$

- `reverse_uniform` bounds a length-$n$ segment with zero terminal error and additive radius $R$ by $nR\prod_i a_i$. For $r_i^\pm\le r$, `uniform_inversion` gives $4Lr e^{2\eta}$.
- `updated_stream` bounds the changed coordinate. `component_envelope` applies both inequalities in reverse layer order, starting at zero. At **every** boundary the Euclidean error is at most $\sqrt{b_u^2+b_v^2}$ using the corresponding budgets
  $b'_v=b_v+K_G b_u/L+2r_G$ and $b'_u=b_u+K_F b'_v/L+2r_F$.
- `segment_error` and `anchor_reset` give $4Kr\exp(2\eta K/L)$ at any layer boundary. Loading the stored endpoint makes its error zero. The proof uses only transitions in that segment, including a possible short final segment.
- `anchor_storage` counts distinct boundaries $0,K,2K,\ldots$ through $L$, adding $L$ if necessary. For $K>0$ the count is $1+\lceil L/K\rceil$. At $L=K^2$ this is $K+1$, hence $\Theta(\sqrt L)$ buffers. This growth rules out logarithmic storage.

Local rounding bounds are inputs. An error relative to a real input must also account for input quantization.

## Learned lane certificates (report §2.5)

`delay_contraction` proves that a zero-padded shift cannot increase the Euclidean norm. `scan_formula` identifies the finite sum of shifts with $z_t=\sum_{k=0}^t\lambda\rho^k v_{t-k}$. `scan_norm` sums the geometric majorant to give $\|z\|_2\le|\lambda|\|v\|_2/(1-|\rho|)$ for $|\rho|<1$.

For a fixed hit set, `gather_energy` groups output energy by source. Write $W_i=\sum_{t:\pi(t)=i}g_t^2$ over hits. `gather_optimum` proves that the squared norm is $\max_i W_i$ and constructs a unit vector at a maximizing source, including when all gates vanish. `gather_fanout` bounds this maximum in the energy inequality by $g_{\max}^2 f_\pi$ for gates in $[0,g_{\max}]$. Misses contribute zero.

Apply `schur_bound` to the vector of lane norms. For $A_F=|M_F|\operatorname{diag}(C_j)$ with the preceding lane gains and $A_G=|M_G|$, weighted Cauchy–Schwarz gives the branch certificate $\sqrt{\|A\|_1\|A\|_\infty}$. The report adds a factor of $1.01$ for numerical slack and uses the unit Lipschitz bound for tanh. Feature-dependent gates would need an additional derivative estimate.

## Gradient replay (report §3.1, equation 5)

`Pullback.Valid` bounds both transposed Jacobians, their difference on the two states, and the local arithmetic residual. `adjoint_perturbation` inserts the replay operator applied to the cached adjoint. `reference_adjoint` bounds the incoming cached norm by $U_i=U\prod_{j>i}a_j$. The private lemmas `suffix_step` and `suffix_le` factor a suffix and compare it to the full product.

With a common terminal adjoint, `replay_vjp` constructs $d_M=0$ and the descending budgets

$$
d_i=a_i d_{i+1}+h_i e_i U_i+r_i^x,\qquad
p_i=b_i d_{i+1}+t_i e_i U_i+r_i^\theta.
$$

Here $a_i,b_i$ bound state and parameter Jacobians, while $h_i,t_i$ bound their variation in the state. The theorem bounds each state-adjoint error by $d_i$ and the joint gradient error for disjoint blocks by $E_g=\sqrt{\sum_i p_i^2}$. Tied contributions require aggregation before taking norms. The comparison is to the cached trajectory.

`suffix_error` controls every remaining segment. In exact VJP arithmetic, `scaled_vjp` uses $b_i,h_i,t_i\le C_0/L$ and $e_i\le E$ to give

$$
d_i\le 2C_0 U A_*^2 E,\qquad
E_g\le\sqrt{2/L}\, C_0 U(2C_0 A_*^2+A_*)E .
$$

## Literal basis probes (ATG §8)

For $r>0$, run the same fixed controls on the $r$ basis inputs. `probeTable` stacks their recovered columns as $X$. `basis_probe_norm` gives $\|I_r\|_F=\sqrt r$ and $\|X-I_r\|_F^2=\sum_j\|X_j-e_j\|_2^2$. Thus column bounds $B_j$ from (4) allow $\delta^2=\sum_j B_j^2/r$. An arbitrary minibatch lacks this diagonal target.

When $0\le\delta<1$, `cosine_projection` completes the square for projection onto the line through $X$. Relative error at most $\delta$ against nonzero $Y$ implies $X\ne0$ and $\gamma^2=\langle X,Y\rangle^2/(\|X\|^2\|Y\|^2)\ge1-\delta^2>0$.

`basis_probe_deficit` takes `correlation_lower` explicitly from `Arithmetic-tensor.tex`, lines 2381–2389, theorem `modular:thm:hyperedge`. For $Y=I_r$ and positive absolute cosine, the premise is $w(Y)\le P(X)+\Delta\log_2(\gamma^{-2})$, where $P$ is the supremum over ordinary flat systems. Monotonicity for $\Delta\ge0$ gives

$$
w(I_r)-P(X)\le\Delta\log_2\!\left(\frac{1}{1-\delta^2}\right).
$$

The two-site test uses $\Delta=1$. Existence of the modular spectral flat remains external.

## Reproduction (report §5.2)

~~~sh
lake build --wfail MLResearch.ATGReversibleShearStability
lake env lean --trust=0 -DwarningAsError=true MLResearch/ATGReversibleShearStability.lean
python3 -B -Werror atg_reversible_shear_stability_experiments.py
~~~

The deterministic script compares direct, sequential and dyadic scans, checks five-point derivatives, and exercises exact equality cases. Its binary64 fixture uses a linear branch and a quadratic branch on a checked bounded interval. Rational evaluation on the recorded operands isolates local residuals. At 101 layers the peak drift was $3.47\times10^{-18}$. Spacing 10 reduced the uniform bound from $1.31\times10^{-13}$ to $2.64\times10^{-15}$. The probe check uses exact squared cosines and log rank for two-site matrices. Keeping $s$ of $r$ diagonal entries attains the deficit bound with $\gamma^2=s/r$.

