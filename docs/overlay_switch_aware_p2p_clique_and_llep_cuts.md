# Batch 29 · Track 99 · Switch-local P2P cliques, P0b/P2b crossover, LLEP cuts and 2×GPU/2×CPU two-hit residency

**On 2+2 MI50s, two local leaders beat one cross-switch leader exactly when DDR outruns one uplink** in the two-resource model below. The local groups pay twice the DDR bytes. A fully connected peer matrix alone cannot price that trade. [Lean proofs](../MLResearch/OverlaySwitchAwareP2PCliqueAndLLEPCuts.lean) · [Seeded experiments](../overlay_switch_aware_p2p_llep_experiments.py)

**Keep the `M > 16` default pending a shape sweep.** The two-point fit predicts the first strict win at 21–23 rows on the reference shape. The source reports regime-level figures. It gives no paired timing at 16 and 512 that could establish a replacement cutoff.

## What crosses the switch

At `Llaminar/llaminar@qfn-megakernels` [`ff587b6073`](https://github.com/Llaminar/llaminar/commit/ff587b6073), [MoEOverlayROCmFollowerP2PExchange.h, lines 81–135](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayROCmFollowerP2PExchange.h#L81-L135) checks observed and prepared access both ways, then greedily groups up to eight followers. If all six pairs pass on 2+2, the first group takes all four. The missing input is shared-link cost. [Greedy replay](../overlay_switch_aware_p2p_llep_experiments.py#L24) · [Track 84](planner_pcie_fabric_cut_model.md) · [Track 88](planner_p2p_access_and_switch_routing.md)

For P0b, read the table in units of $B_{\rm in}$. For P2b, swap inbound and outbound counts and use $B_{\rm out}$. A peer copy visits each traversed switch once. The merged leader is on A, with $k_a,k_b\ge1$ and $K=k_a+k_b$.

| Placement | A (in, out) | B (in, out) | DDR | Crossbars (A, B) |
|---|---:|---:|---:|---:|
| Direct, all on A | $(K,0)$ | (0, 0) | $K$ | $(K,0)$ |
| One local star on A | (1, 0) | (0, 0) | 1 | $(K,0)$ |
| Merged | $(1,k_b)$ | $(k_b,0)$ | 1 | $(K,k_b)$ |
| Two local stars | (1, 0) | (1, 0) | 2 | $(k_a,k_b)$ |

One local star saves $(K-1)/K$ of both DDR and uplink traffic, **75% at K=4**. Let $B=B_{\rm in}+B_{\rm out}>0$, $U$ be the common full-duplex rate per uplink direction and $D$ the combined DDR rate. Sum the separate broadcast and fold floors. With positive rates,

$$
T_{\rm local}=B\max(1/U,2/D),\qquad T_{\rm merged}=B\max(k_b/U,1/D).
$$

Thus $T_{\rm local}<T_{\rm merged}$ iff $k_b>1$ and $2U<k_bD$. Local peer count drops out. Leader serialization, root, crossbar and compute can mask the difference. [Savings](../MLResearch/OverlaySwitchAwareP2PCliqueAndLLEPCuts.lean#L77) · [Volumes](../MLResearch/OverlaySwitchAwareP2PCliqueAndLLEPCuts.lean#L87) · [Exact test](../MLResearch/OverlaySwitchAwareP2PCliqueAndLLEPCuts.lean#L109) · [2+2](../MLResearch/OverlaySwitchAwareP2PCliqueAndLLEPCuts.lean#L122)

[Wire floors](../overlay_switch_aware_p2p_llep_experiments.py#L65) in µs use 1 MiB in, 2 MiB out, 128/130 encoding and synthetic 48 GB/s DDR. The Gen4 x16 two-leader case hits DDR first.

| Uplink | One switch, 1×4 | Two switches, 1×4 | Two switches, 2×2 |
|---|---:|---:|---:|
| Gen3 x8 | 399.36 | 798.72 | 399.36 |
| Gen3 x16 or Gen4 x8 | 199.68 | 399.36 | 199.68 |
| Gen4 x16 | 99.84 | 199.68 | 131.07 |

## Where P0b and P2b pay

[MoEOverlayROCmFollowerP2PExchange.h, lines 208–235](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayROCmFollowerP2PExchange.h#L208-L235) reports **+33 µs/layer** grouped and separate prefill savings of **250–350** for P0b and **2,500–3,400** for P2b on Switch #1. The default enables both above `kMaxMappedFollowerSmallGroupedRows` (16). With equal compute, row bytes $b$, effective rates $R_h,R_s$ and $H=2\tau_{\rm bar}+\tau_{\rm skew}$,

$$
T_{\rm direct}-T_{\rm p2p}=M\Delta-H,\qquad
\Delta=b\left((K-1)/R_h-1/R_s\right).
$$

For $\Delta>0$, P2P loses below $M^*=H/\Delta$, ties there and wins from $\lfloor M^*\rfloor+1$. For $H\ge0$ and $\Delta\le0$ it never wins. At positive overhead and slope, increasing K or b or slowing the host lowers the threshold, while raising overhead increases it, all else fixed. [Gap](../MLResearch/OverlaySwitchAwareP2PCliqueAndLLEPCuts.lean#L144) · [Crossover](../MLResearch/OverlaySwitchAwareP2PCliqueAndLLEPCuts.lean#L150) · [Integer rule](../MLResearch/OverlaySwitchAwareP2PCliqueAndLLEPCuts.lean#L160) · [Monotonicity](../MLResearch/OverlaySwitchAwareP2PCliqueAndLLEPCuts.lean#L174)

[Calibration](../overlay_switch_aware_p2p_llep_experiments.py#L113) assigns +33 at 16 and $-S$ at 512 to the combined path, using the P2b range alone for $S$. This gives $\Delta=(33+S)/496$, $H=33+16\Delta$. For $S=2950$, $M^*=21.4871$. Two points identify only the slope and intercept. The sensitivity sweep assumes $b=6d_{\rm model}$, $R_s=4R_h$ at K=4, width 2560, Gen3 x16, and doubles only $R_h$ for Gen4. Each cell gives the first winning row at widths 2560 / 3072 / 4096.

| K | Gen3 | Gen4 |
|---:|---:|---:|
| 2 | 79 / 66 / 50 | 237 / 197 / 148 |
| 4 | 22 / 18 / 14 | 48 / 40 / 30 |
| 8 | 9 / 8 / 6 | 19 / 16 / 12 |

## LLEP undercharges shared links

[LeastLoadedExpertAssignment.h, lines 200–263](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/LeastLoadedExpertAssignment.h#L200-L263) computes `transferCriticalPathSlotCount` as $e=\max_p\max(\mathrm{out}_p,\mathrm{in}_p)$ on a valid manifest. For equal payloads, count directed crossings of every retained tree prefix. A staged transfer visits RAM once to write and once to read, even below a common switch. With rates in payloads per endpoint slot and $s$ staged transfers, the least whole budget satisfying these capacity constraints is

$$
c=\max\left(e,\max_b\left\lceil\max(O_b,I_b)/r_b\right\rceil,
\left\lceil 2s/r_{\rm DDR}\right\rceil\right).
$$

At unit rates, $k$ independent A-to-B pairs give $e=1,c=k$. For `0→2` and `1→3`, that is **1 versus 2**. Staging gives **1 versus $2k$** on a shared DDR channel. This is a lower bound on scheduling time. [Capacity proof](../MLResearch/OverlaySwitchAwareP2PCliqueAndLLEPCuts.lean#L253) · [Matchings](../MLResearch/OverlaySwitchAwareP2PCliqueAndLLEPCuts.lean#L303)

[DeviceMoERebalanceLoadSpreadProof.h, lines 53–74](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/DeviceMoERebalanceLoadSpreadProof.h#L53-L74) checks a nonempty ownership wave. With the other [policy checks](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/DeviceMoERebalancePolicyShared.h#L1540-L1651) held fixed and passing, only the floor depends on the magnitude of positive slots. For positive gain $g$ and minimum $f$, changing $e$ to $c$ newly rejects exactly $ef\le g<cf$. Every surviving receipt passes the old test. [Implication](../MLResearch/OverlaySwitchAwareP2PCliqueAndLLEPCuts.lean#L320) · [Strict witness](../MLResearch/OverlaySwitchAwareP2PCliqueAndLLEPCuts.lean#L336)

[Seed 290099](../overlay_switch_aware_p2p_llep_experiments.py#L208) drew 200 waves per topology, 1–12 transfers each, at fractional and integer rates. A separate [capacity search](../overlay_switch_aware_p2p_llep_experiments.py#L180) agreed on every budget. **91/200** dual-switch waves and **171/200** GPU/CPU waves undercounted. At $f=3$ the tightened test removed all **819** and **4,431** false (wave, gain) pairs respectively. The hybrid fixture explicitly relays each copy through RAM. The counts measure disagreement with the cut floor, with no hardware profitability claim.

## Two GPU shards and two CPU workers

[QFN §10.3, lines 883–892](qfn_empirical_trained_qfn_mi50_audit.md) reports `rc == 1` for 50–60% of **active experts in one window**. Some return next window. The fraction $\phi$ of **cold experts seen only once over the whole horizon** is a separate input. The reported 6–11× migration reduction used a multi-domain base, prefill priming, capped swaps and EWMA-LFU together.

On $N$ cold experts of size $b_e$, immediate promotion uploads $Nb_e$ bytes and wastes $\phi Nb_e$. With no eviction or cap, `rc >= 2 || seen_windows >= 2` uploads $(1-\phi)Nb_e$ and gives up one potential hit per recurring expert when promotion follows the triggering touch. At $\phi=0.5$–$0.6$ the byte ratio is **2–2.5×**. At $\phi=1$ the filter uploads nothing. A cap can save more bytes and lose more hits. [Trigger](../MLResearch/OverlaySwitchAwareP2PCliqueAndLLEPCuts.lean#L351) · [Waste](../MLResearch/OverlaySwitchAwareP2PCliqueAndLLEPCuts.lean#L398) · [Ratio](../MLResearch/OverlaySwitchAwareP2PCliqueAndLLEPCuts.lean#L411) · [Lost hits](../MLResearch/OverlaySwitchAwareP2PCliqueAndLLEPCuts.lean#L429)

Let $R=(1-\phi)N$, $J$ be hits after the second touch, $v$ the saving per hit and $p$ the exposed cost per promotion. Over static, two-hit earns $Jv-Rp$ and LRU earns $(J+R)v-Np$. Two-hit strictly wins both iff **$Jv>Rp$ and $\phi Np>Rv$**. For $R>0$ and $r\ge2$ total touches per recurring expert this reduces to $p<(r-2)v$ and $(1-\phi)v<\phi p$. [General](../MLResearch/OverlaySwitchAwareP2PCliqueAndLLEPCuts.lean#L442) · [Uniform](../MLResearch/OverlaySwitchAwareP2PCliqueAndLLEPCuts.lean#L472) · [Online replay](../overlay_switch_aware_p2p_llep_experiments.py#L272)

**No unconditional win in the capped replay.** The [OOS JSON](qfn_batch20_outofsample_validation.json) supplies static decode hits of 25.4032%, 50.1008% and 62.0363% at C=50, 128 and 192, plus held-out mean active counts of 43.7 and 69.1. [Synthetic traces](../overlay_switch_aware_p2p_llep_experiments.py#L297) match those hit totals to the nearest route over 96 windows, refreshing working sets every eight. LRU and two-hit publish between windows. The replay omits prefill priming. [Two-hit](../overlay_switch_aware_p2p_llep_experiments.py#L328) uses four-window history, half-decay scores and at most eight promotions across both shards.

At C=50 and about 55% singletons, f7 uploads fell from 21.7 to 8.0 per window and hits fell from 50.5% to 39.4%. At an illustrative 75 µs saved per hit, two-hit beats both baselines only for exposed copy costs **(48.50, 105.08) µs** on f7 and **(15.52, 50.49) µs** on f15, rounded. [Pricing](../overlay_switch_aware_p2p_llep_experiments.py#L374) divides the JSON's Gen4/Gen3 transfer budgets by 768 swaps. Each backend scenario covers two window sizes, three capacities and three singleton targets (50%, 55%, 60%). No hardware was timed.

| Scenario | µs/copy | Wins at 100% exposed | 50% | 25% |
|---|---:|---:|---:|---:|
| 2×CUDA / 2×CPU, Gen4 | 130.59 | 0/18 | 3/18 | 3/18 |
| 2×ROCm / 2×CPU, Gen3 | 261.17 | 0/18 | 0/18 | 3/18 |

## C++ changes to test at `ff587b6073`

1. In `ensureInitialized`, retain both access checks and the eight-peer cap. Compare the greedy group and switch-local alternatives using negotiated ancestor links before [allocating slabs](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayROCmFollowerP2PExchange.h#L136-L200). In [`bindingFor`](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/MoEOverlayROCmFollowerP2PExchange.h#L225-L273), determine the active dense peer count before choosing default flags. Benchmark direct, P0b, P2b and both per shape, skew and topology. Preserve explicit overrides, slab checks and singleton fallback.
2. Pass compact route masks and rational rates through [RoutedExpertAssignmentPolicyShared.h, lines 126–159](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/RoutedExpertAssignmentPolicyShared.h#L126-L159). Tighten both LLEP slot sites [1520–1545](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/LeastLoadedExpertAssignment.h#L1520-L1545) and [1901–1925](https://github.com/Llaminar/llaminar/blob/ff587b6073/src/v2/execution/moe/LeastLoadedExpertAssignment.h#L1901-L1925). For native ownership swaps, seal the same cut accounting in `requested_payload_slots` before publication. Preserve manifest validation, check overflow and flag unknown rates. Keep spread units separate from time.
3. For hybrid residency, track window counts per expert, rank qualified misses by decayed frequency and publish completed shadow copies at the next boundary. Charge measured exposed time and displaced hits against the static base. Log per-layer uploads, CPU fallbacks and hit deltas separately for CUDA and ROCm.

## Verification

All 30 public theorems passed the four repository checks with the temporary umbrella import. The audit covered 117 modules and 19,425 declarations at trust zero. The umbrella was restored byte-for-byte. Standalone checks from the repository root follow.

```sh
export PATH="$HOME/.elan/bin:$PATH"
lake env lean --trust=0 -DwarningAsError=true MLResearch/OverlaySwitchAwareP2PCliqueAndLLEPCuts.lean
python3 overlay_switch_aware_p2p_llep_experiments.py
```
