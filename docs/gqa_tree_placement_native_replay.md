# Batch 28 · Track 95 · Tree-optimal sparse GQA placement and 0-ULP replay

**One placement minimizes traffic on every tree edge simultaneously.** In a synthetic two-GPU QFN instance it transfers **397,312 B** against **2,097,152 B** for the better uniform policy, a **5.2783505×** ratio. With explicit mailboxes, logical HBM bytes fall only **4.71%**. Runtime savings and planner overhead on live Llaminar hardware remain unmeasured. [Proposition 5](../MLResearch/GQATreePlacementAndNativeReplay.lean#L402) · [Worked witness](../MLResearch/GQATreePlacementAndNativeReplay.lean#L631) · [Solver](../gqa_tree_placement_native_replay_experiments.py#L203)

## What crosses the link

All queries start at A and outputs return to A. Each row selects 512 complete four-token pools. Rows 0–15 share 511 A-local pools and one B-local pool. Rows 16–31 share 512 B-local pools including that same B pool. IDs are replicated. There are **1,023 distinct pools**. Lean combines each query and output into one net with the same endpoints. Python transports them separately in opposite directions. [Payloads](../MLResearch/GQATreePlacementAndNativeReplay.lean#L578) · [Cut in bytes](../MLResearch/GQATreePlacementAndNativeReplay.lean#L607)

| Placement | Pool equivalents | Interconnect B | Logical HBM B excluding planner |
|---|---:|---:|---:|
| All A | 512 | 2,097,152 | 72,155,136 |
| All B | 511 + 32 × 6 = 703 | 2,879,488 | 73,719,808 |
| First 16 at A, last 16 at B | 1 + 16 × 6 = 97 | 397,312 | 68,755,456 |

**The split is uniquely optimal over all $2^{32}$ assignments.** One first-group row at B forces all 511 A pools across. One second-group row at A forces all 512 B pools across. At the optimum only the common B pool and 16 query/output pairs travel. [Global bound](../MLResearch/GQATreePlacementAndNativeReplay.lean#L621)

**Count distinct transfers saved.** One FP16 KV pool costs $4(256+256)2=4{,}096$ B. If relocation needs no new remote KV, twelve FP32 Q/O pairs cost 24,576 B and break even at six pools. Six siblings break even at three pools. Twelve FP16 queries with FP32 outputs cost 18,432 B, or 4.5 pools. A pool still needed by another row saves zero bytes on that edge. [Exact thresholds](../MLResearch/GQATreePlacementAndNativeReplay.lean#L533) · [Strict savings](../MLResearch/GQATreePlacementAndNativeReplay.lean#L542)

## Why the cuts fit together

Each immutable payload forms one net containing its producer and all consumers. Charge its bytes once if endpoints lie on both sides. The single-net indicator is submodular, and summing with nonnegative weights preserves the inequality. Complement symmetry then gives posimodularity. [Indicator](../MLResearch/GQATreePlacementAndNativeReplay.lean#L47) · [Sum](../MLResearch/GQATreePlacementAndNativeReplay.lean#L74) · [Symmetry](../MLResearch/GQATreePlacementAndNativeReplay.lean#L83) · [Differences](../MLResearch/GQATreePlacementAndNativeReplay.lean#L95)

For each nonroot subtree $D_u$, pin its terminals inside and the others outside. Intersect all minimum source sides to get $X_u^*$. For nested terminal sets, intersection and union preserve feasibility and optimality. For disjoint sets the two differences do the same. The least optimal sides therefore follow the tree. Assign a task to the deepest side containing it, defaulting to the root. This fixes every pin and realizes each side exactly. [Least optimum](../MLResearch/GQATreePlacementAndNativeReplay.lean#L144) · [Nesting](../MLResearch/GQATreePlacementAndNativeReplay.lean#L170) · [Disjointness](../MLResearch/GQATreePlacementAndNativeReplay.lean#L184) · [Placement](../MLResearch/GQATreePlacementAndNativeReplay.lean#L298) · [Pins](../MLResearch/GQATreePlacementAndNativeReplay.lean#L317)

The union of endpoint paths uses edge $u$ exactly when the net crosses $X_u=x^{-1}(D_u)$. For every pinned assignment and nonnegative link prices,

$$
C(x)=\sum_{u\ne r}\ell_u f(X_u)
\ \ge\ \sum_{u\ne r}\ell_u\lambda_u=C(x^*),
\qquad f(X_u^*)=\lambda_u.
$$

For independent labels of $b_n$ bytes the ATG copy matrix tests equality of the shared tuple. Local-only labels duplicate rows or columns. Selecting one representative per tuple recovers an identity minor, so $\log_2 r_u=8f(X_u)$. Charging full bytes for derived intermediates assumes a prescribed transport plan. Coding or recomputation can change the problem. [Minimal span](../MLResearch/GQATreePlacementAndNativeReplay.lean#L356) · [Edge criterion](../MLResearch/GQATreePlacementAndNativeReplay.lean#L362) · [Cost](../MLResearch/GQATreePlacementAndNativeReplay.lean#L393) · [Cut rank](../MLResearch/GQATreePlacementAndNativeReplay.lean#L439)

**The planner solves $P-1$ directed cuts.** Each net contributes two auxiliary vertices, one capacity arc and two incidence arcs per endpoint. The expansion has $|V|+2H$ vertices and $2I+H$ arcs before terminal constraints. One plus total payload weight suffices for infinite capacity. At maximum flow no residual arc leaves any minimum source side. The source-reachable set is itself minimum and lies inside every minimum side. [Dinic expansion](../gqa_tree_placement_native_replay_experiments.py#L20) · [Assignment](../gqa_tree_placement_native_replay_experiments.py#L85)

**640/640 exhaustive checks passed** over 206,635 assignments, 160 cases each for chains, stars, binary trees and two-switch trees with costlier uplinks. Independent path enumeration checked total cost, each edge minimum and the intersection of all minimizing sides, including ties. [Routes](../gqa_tree_placement_native_replay_experiments.py#L114) · [Enumeration](../gqa_tree_placement_native_replay_experiments.py#L133) · [Topologies](../gqa_tree_placement_native_replay_experiments.py#L158)

Batch 26’s [rooted PCIe path prefixes](../MLResearch/PlannerPCIeFabricCutModel.lean#L63) give compatible descendant cuts. **Every site must be able to run every task with unrestricted capacity.** The two-switch fixture assumes compute at the branch points and root. Passive switches violate that assumption. [Directional link time](../MLResearch/PlannerPCIeFabricCutModel.lean#L88), [P2P eligibility](../MLResearch/PlannerP2PAccessAndSwitchRouting.lean#L22), host staging and concurrent resource contention require separate checks.

## Exact replay and accounting

**98,304/98,304 FP32 outputs matched bit for bit.** Lean proves prefix equality for a fixed deterministic transition sequence. Keep selection and tie order, causal tails, token ordinals, tile and split slots, lane reductions, FMA policy, casts, exponentials and final merges identical. Python runs one split with 64-token tiles and separate binary32 multiply and add. It compares a local run with a second run using only the planned device caches and returned output bytes. Different hardware must independently qualify its floating-point semantics. [Induction](../MLResearch/GQATreePlacementAndNativeReplay.lean#L464) · [Online softmax](../gqa_tree_placement_native_replay_experiments.py#L245) · [Delivery and comparison](../gqa_tree_placement_native_replay_experiments.py#L281)

For $g$ siblings, widths $a,c$, $z_i$ tokens and $t_i$ tiles, equation (25) counts $g\sum_i[2(a+c)z_i+2z_i-1+(c+2)(t_i-1)]$ arithmetic operations. Each later tile rescales the old state. The 32 rows give **805,306,368** leading QK+PV FLOPs, **809,950,080** arithmetic operations, **798,336** exponentials and **786,048** max comparisons. [Derivation](../MLResearch/GQATreePlacementAndNativeReplay.lean#L491) · [Counts](../MLResearch/GQATreePlacementAndNativeReplay.lean#L550) · [Python check](../gqa_tree_placement_native_replay_experiments.py#L189)

Equation (26) charges one KV fetch per sibling group, Q/O and four-byte IDs, giving **67,960,832 B** with no cross-row reuse. Equation (27) adds two bytes per transmitted byte plus planner traffic for staged mailboxes. Unreplicated IDs would add $4(P-1)\sum_i k_i$ wire bytes for a root broadcast. Physical HBM traffic depends on caches and staging. [Row sums](../MLResearch/GQATreePlacementAndNativeReplay.lean#L506) · [Mailboxes](../MLResearch/GQATreePlacementAndNativeReplay.lean#L514) · [ID broadcast](../MLResearch/GQATreePlacementAndNativeReplay.lean#L524)

**Keep the single-GPU MI50 path unchanged.** With no device edge there is no interconnect saving. Track 52 saw [88.5% TP4 L2 hits](qfn_empirical_trained_qfn_mi50_audit.md#L431). Two-pass compacted unions added score traffic and bookkeeping and ran at [0.48× TP4 and 0.53× TP1](qfn_empirical_trained_qfn_mi50_audit.md#L455) of baseline.

## Reproduction

The 30 public theorems passed the repository gate with a temporary umbrella import. These standalone checks leave the umbrella unchanged. Python 3.10+ uses only the standard library.

```sh
export PATH="$HOME/.elan/bin:$PATH"
lake env lean --trust=0 -DwarningAsError=true MLResearch/GQATreePlacementAndNativeReplay.lean
python3 gqa_tree_placement_native_replay_experiments.py
```
