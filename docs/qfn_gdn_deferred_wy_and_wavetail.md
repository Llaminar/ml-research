# Track 60 · Deferred WY verification, paired value heads and persistent prefill

A verifier can read all draft outputs from one projection of the initial GDN state and commit any accepted prefix exactly over the reals. At 192 equal tiles on 180 resident workers, an atomic queue alone still takes two waves. Independent subtiles shorten the second wave. The timings below identify which effects have been measured on GPUs.

**Geometry.** Batch 19C specifies 36 GDN layers out of 48, 16 key/query heads, 32 adjacent-paired value heads, width 128 and chunk size 64. This gives 64 KiB of FP32 state per value head, 2 MiB per layer and 72 MiB in total. The grounding module assigns **48** value heads to QFN, giving 108 MiB, and assigns the 32-head geometry to Qwen3-Next. It also uses a modulo head mapping. The 72 MiB and pair-specific numbers below use the requested profile and layout. [Grounding geometry](../MLResearch/GDNFusedWYAndParallelScan.lean#L209) · [Grounding layout](../MLResearch/GDNFusedWYAndParallelScan.lean#L140) · [Model configuration audit](qfn_gdn_undo_spec_and_weight_entropy.md#L114)

## Verify and commit

Write $D(b,a)=\prod_{b\le r<a}\lambda_r$ and $\Lambda_a=D(0,a)$. Stack the rows of $K$ and $Q$ for a single projection of $S_0$. For $s<t$, form $L_{ts}=\beta_t D(s+1,t+1)\,k_t^\top k_s$, with zero elsewhere. Then $A=I+L$ has determinant one. In the first $a$ rows, multiplying $A$ by its inverse never uses a column of $A$ beyond the prefix. This gives the leading block identity $(A^{-1})_{<a,<a}=(I_a+L_{<a,<a})^{-1}$, including $a=0$. [Determinant](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L32) · [Principal prefix inverse](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L40)

Solve $U=A^{-1}B$ with $B_t=\beta_t(v_t-\Lambda_{t+1}k_t^\top S_0)$. Its rows are exactly the serial gated residuals. With $w_t=k_t$, one publication after acceptance gives

$$S_a=\Lambda_a S_0+\sum_{t<a}D(t+1,a)\,w_t u_t^\top.$$

The correction has rank at most $a$. The suffix product equals $\Lambda_a/\Lambda_{t+1}$ whenever the denominator is nonzero and also handles decay resets. Projecting the formula at $a=t+1$ gives every post-update readout from the cached query projection and the log. The Python projection visits each base scalar once and broadcasts it to all draft rows. Actual HBM reads depend on tiling and residency. [Solved residual](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L169) · [Prefix commit](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L205) · [Rank bound](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L226) · [Decay quotient](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L88) · [Projected commit](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L130) · [Read-only verification](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L216)

| Draft steps | WY log per head | Snapshot stack per head | Snapshot/log | Normalized state intensity, serial → resident |
|---:|---:|---:|---:|---:|
| 1 | 1 KiB | 64 KiB | 64× | 1 → 1 |
| 4 | 4 KiB | 256 KiB | 64× | 1 → 4 |
| 8 (f7) | 8 KiB | 512 KiB | 64× | 1 → 8 |
| 16 (f15) | 16 KiB | 1,024 KiB | 64× | 1 → 16 |

The payload ratio is $4Md^2/(8Md)=d/2$ at every positive draft length. On partial rejection, copying a saved state back costs 128 KiB per head or 144 MiB across this profile. Verification against an untouched base costs **zero restore bytes**. A successful commit or replay has its own traffic. The intensity column normalizes serial state work to one per endpoint byte and charges a resident block one read and one write. A separate cold commit charges three endpoint transfers and yields $2M/3$. The ratio excludes log traffic, projections and triangular arithmetic. Any HMMA or IMMA path needs separate throughput and precision measurements. The audit reports a shipped 72→1 CUDA restore launch and a separate ROCm compact verifier for M=9…16. [Storage](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L266) · [Restore bytes](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L283) · [Intensity](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L290) · [Audit §7.5C](qfn_empirical_trained_qfn_mi50_audit.md#L337) · [§7.6A](qfn_empirical_trained_qfn_mi50_audit.md#L402)

**Binary32.** Take zero keys, $S_0=1+2^{-23}$ and both decays $3/4$. Rounding each serial product gives `0x3f100002`. Multiplying the two decays first gives `0x3f100001`, one ULP lower. Replaying the accepted prefix with the original serial operations preserves state bits for every $a$, including $a=0$. A one-token implementation also needs the same contraction and summation order. Strict output or acceptance parity additionally requires matching the verifier readouts. For $T=A^{-1}$ and solve residual $R=A\widehat U-B$, the exact error is $TR$. With a prefix reconstruction matrix $H$, its contribution to state error is bounded by $\|H\|_\infty\|T\|_\infty\|R\|_\infty$. Forming $H$ and rounding the final accumulation can add further error. [Binary32 witness](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L299) · [Serial replay](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L250) · [Residual error bound](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L307)

## Paired value heads

For heads $2h$ and $2h+1$, both raw Gram matrices depend only on $Q_h,K_h$. Sharing halves the modeled Q/K panel loads. At C=64 it saves **8,388,608 MACs per dense Gram**, or 16,777,216 for both per layer per chunk. The scaled inverse also depends on the gates. With unit scalar keys/query and zero base, let A use constant $(\beta,\lambda)=(1,1)$ and B use $(1/2,1/2)$ with values $(2,0)$. B's second readout is $1/4$. Borrowing A's inverse with B's own right-hand side and decay gives $-1/2$. Distinct gates can still yield the same inverse, for example with orthogonal keys. [Pairwise Grams](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L323) · [Dense work](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L335) · [Divergent-gate witness](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L350)

The resource proof fixes a layout. With 16 key rows per wave64 and 32 other live VGPRs per lane, one width-128 accumulator uses 64 registers total. Two full heads require 96, and **64 value columns per head** is the largest paired width that fits the 64-register budget. Four waves then fill a 64 KiB SIMD register file. Single-buffer BF16 Q/K and paired V panels use 64 KiB at full width or 48 KiB at half width. On sm_86 the latter fits static shared memory, and the former fits the 99 KiB opt-in block limit. The SM has 100 KiB. A 48 KiB panel also limits MI50 to one CTA per 64 KiB LDS and rules out three such CTAs per 3090 SM. The grid sizes below therefore describe separate residency scenarios. Spill counts, register allocation and actual occupancy require a compiled kernel. The audit records regressions for a paired CUDA variant and a half-tile variant. [VGPR budget](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L368) · [Shared-memory budget](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L376) · [AMD specifications](https://rocm.docs.amd.com/en/docs-6.2.0/reference/gpu-arch-specs.html) · [NVIDIA Ampere tuning guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html) · [Audit §7.10](qfn_empirical_trained_qfn_mi50_audit.md#L553) · [§7.11](qfn_empirical_trained_qfn_mi50_audit.md#L592)

## Persistent scheduling

Tile $t$ belongs to CTA $t\bmod G$ in round $\lfloor t/G\rfloor$. With $G<T<2G$, the first $T-G$ workers take a second tile. At 192/180, 12 work while 168 sit idle in wave two. Overall efficiency is $192/360=8/15$ or **53.33%**. Equal tile times give a 2× jump from 180 tiles. The audit measured 66→134 µs (2.03×) and observed +89…185 µs tails across GDN/QSA. At 192 tiles the same model gives 58.54% for G=164 and 78.05% for G=246. [Modulo waves](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L385) · [Second wave](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L397) · [192/180 cliff](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L413) · [Audit §7.7C](qfn_empirical_trained_qfn_mi50_audit.md#L473)

| 192 tiles on 180 workers | Makespan in tile times before overhead | Successful claims | Serialized cost per claim must be below (tile times) |
|---|---:|---:|---:|
| Whole equal tiles | 2 | 192 | No positive margin |
| Ideal divisible work, one claim per original tile | 16/15 | 192 | 7/1440 |
| 2 equal independent subtiles | 3/2 | 384 | 1/768 |
| 3 equal independent subtiles | 4/3 | 576 | 1/864 |
| 4 equal independent subtiles | 5/4 | 768 | 1/1024 |

For heterogeneous jobs ready at time zero, a linearized queue dispatches each next job to a least-loaded identical worker. The sharp makespan bound is $W/G+(1-1/G)d_{\max}$, where $W$ is total duration. A single positive job attains it. The coarser $W/G+d_{\max}$ has positive slack for every finite grid with positive work. In the 180-worker simulation, jobs of duration 9 at indices 0, 180 and 360 among 540 otherwise unit-duration jobs give static 27 and queued 11. [Graham bound](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L447) · [Equality witness](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L475)

The ideal overhead inequality charges $O_{\rm atom}T$ against the gap between the wave ceiling and average load. At a 66 µs tile time that gives **0.321 µs per claim** under perfect balance. Finite subdivision instead costs $\lceil kT/G\rceil/k$ tile times plus $kT$ successful claims. At 192/180, 15 is the first equal split with a full final wave. These bounds assume independent subtiles, constant tile throughput and serialized claim costs. Extra termination claims, reductions or launch costs consume the same margin. Win #29 measured **−5.26 ms** on IQ4_NL for GDN, QSA and PLE together. The remaining MI50 9.2–11.0 ms gap and the 3090 173→138 ms goal remain empirical targets. [Subtile waves](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L520) · [Ideal break-even](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L531) · [Finite-split break-even](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L537) · [Exact thresholds](../MLResearch/GDNDeferredWYAndWaveTailScheduling.lean#L545) · [Audit §7.10](qfn_empirical_trained_qfn_mi50_audit.md#L536) · [§7.12](qfn_empirical_trained_qfn_mi50_audit.md#L615)

## Reproduction

The seeded Python run checks every prefix at M=4, 8 and 16 against independent dense serial updates and Gauss–Jordan prefix inverses. It exercises width 128, a separate decay-reset case, and general strict lower matrices. Maximum absolute FP64 errors were **2.78 × 10⁻¹⁶** for inverse entries, **1.11 × 10⁻¹⁶** for states and **1.67 × 10⁻¹⁶** for readouts. [Experiment](../qfn_gdn_deferred_wy_wavetail_experiments.py)

```sh
lake env lean --trust=0 -DwarningAsError=true MLResearch/GDNDeferredWYAndWaveTailScheduling.lean
python3 -B -Werror qfn_gdn_deferred_wy_wavetail_experiments.py
```
