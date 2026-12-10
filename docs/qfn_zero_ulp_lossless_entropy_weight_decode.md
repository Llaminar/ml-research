# Batch 25 · Track 83 · Zero-ULP lossless entropy weight decode

The CPU replay recovered every BF16 bit pattern and every signed INT8 lane exactly. A 32,768-weight Gaussian BF16 matrix shrank from **65,536 to 45,712 bytes**. On Q8_0, four-bit lanes saved **18.62% and 26.06%** on two high-crest matrices and **expanded the Gaussian matrix by 47.92%**. For a GPU kernel, the relevant second test is whether decoding fits in the compute time left *after* compression shortens the read. [Reproducible experiment](../qfn_zero_ulp_lossless_entropy_weight_experiments.py) · [Full-hiding condition](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L204)

## Floating-point weights

ZipServ's TCA-TBE assigns tags 1–7 to a matrix's most frequent consecutive seven-exponent window. Each 8×8 fragment stores three 64-bit tag planes. A hit stores the original sign and mantissa. Tag zero stores the whole word. A population count of earlier occupied lanes locates the payload, so a consumer can reconstruct one word at a time. ZipGEMM uses this property to feed Tensor Core registers. The replay uses the same tag and payload rule with sequential fragments and a one-byte window start. [Fan et al., ASPLOS 2026, Algorithm 1 and §4.2](https://arxiv.org/html/2603.17435v1) · [Bitmap inverse](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L31) · [BF16 word identity](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L62) · [F32 word identity](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L66)

For a native width $W$ with eight exponent bits, the payload costs $B=3+(W-8)p_3+W(1-p_3)=W+3-8p_3$ bits/weight. Both widths break even at $p_3=3/8$. For BF16 and $0.96\le p_3\le1$, the exact range is **11–11.32 bits**, a **29.25–31.25%** cut. The exact raw/payload ratio ranges from **400/283 to 16/11** (about 1.41–1.45×). For F32 the corresponding width is 27–27.32 bits. A seven-symbol window covering uniformly distributed exponent bytes gives $p_3=7/256$ and **+17.3828125%**. A frozen window with disjoint support attains the **+18.75%** worst case. [Width law](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L79) · [Break-even](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L93) · [BF16 interval](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L97) · [Expansion criterion](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L261) · [Uniform source](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L265) · [Worst case](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L269)

The table counts actual serialized bytes. Shape and format are known to the consumer. TBE bits/weight exclude the one-byte window start included in **wire B**. Raw sizes are 65,536 B for each BF16 matrix, 655,360 B for each router matrix, and 131,072 / 31,872 B for the two controls. $H$ is empirical exponent entropy in bits. **Huff** is the exact optimal binary Huffman payload on the observed frequencies plus literal sign/mantissa, reported in bits/weight and rounded for display. DFloat11's BF16 Shannon floor is $8+H$, giving an exact TBE gap of $11-8p_3-H$. For the Gaussian BF16 fixture the floor is 10.53774, Huffman costs 10.58469, and TBE costs 11.15991. The F32 extension uses $24+H$. [Kraft and gap proof](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L109) · [Huffman bit count](../qfn_zero_ulp_lossless_entropy_weight_experiments.py#L130)

| Matrix or control | First exponent | Exact $p_3$ | $H$ | Huff | TBE | Wire B |
|---|---:|---:|---:|---:|---:|---:|
| BF16 Gaussian | 116 | 32,113/32,768 | 2.53774 | 10.58469 | 11.15991 | 45,712 |
| BF16 Laplace | 116 | 31,191/32,768 | 2.84486 | 10.88120 | 11.38501 | 46,634 |
| BF16 heavy tail | 116 | 31,259/32,768 | 2.70368 | 10.74036 | 11.36841 | 46,566 |
| F32 router Gaussian | 116 | 159,170/163,840 | 2.54122 | 26.57004 | 27.22803 | 557,631 |
| F32 router Laplace | 117 | 154,903/163,840 | 2.83019 | 26.85392 | 27.43638 | 561,898 |
| F32 router heavy tail | 117 | 155,456/163,840 | 2.68128 | 26.72076 | 27.40938 | 561,345 |
| BF16 uniform, 256 exponents | 0 | 1,792/65,536 | 8.00000 | 16.00000 | 18.78125 | 153,857 |
| BF16 uniform, 249 outside frozen window | 0 | 0/15,936 | 7.96000 | 15.97189 | 19.00000 | 37,849 |

The matrices are seeded synthetic draws. The floating heavy-tail fixture mixes 97% background Gaussian with 3% at 12× its scale. The 64×2,560 router slice uses the RMS implied by the live L0 router's Frobenius norm, $28.6934/\sqrt{512\times2560}$. The same capture gives a 248,320×2,560 Q8_0 LM head with stable rank 5.56105. A spectrum alone does not determine a narrow-lane fraction or exponent histogram. [Live numerical profile, static weights](qfn_live_numerical_profile_q4kxl.json)

Variable code lengths introduce an instruction cost on a bit-at-a-time SIMD traversal. With 31 one-bit lanes and one eight-bit lane, 217 of 256 lane-steps are idle. DFloat11 uses hierarchical lookup tables in SRAM and coordinates thread bit positions. Its complete format also pays for metadata. A four-byte offset per 64 weights alone consumes a 0.5-bit/weight Huffman advantage. Charge any random-access TBE directory, alignment and tail padding on the same basis. ZipMoE applies bit-field separation to BF16 expert loading with cache-aware scheduling. The signed Q8_0 codec below is a separate experiment on already-quantized weights. [Zhang et al., NeurIPS 2025](https://arxiv.org/abs/2504.11651) · [Yang et al., ICML 2026, ZipMoE](https://proceedings.mlr.press/v306/yang26ds.html) · [Warp waste](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L275) · [Table overhead](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L281)

## Quantized K32 blocks

Keep both FP16 scale bytes verbatim. Write a 32-bit overflow bitmap, $m$ low bit planes of 32 bits each, then one original byte for each overflow in lane order. A clear bit selects sign extension from $m$ bits. If $q_m$ is the fraction in $[-2^{m-1},2^{m-1}-1]$, the exact cost is $b(m,q_m)=2+4+4m+32(1-q_m)$ bytes/K32. It beats 34 B precisely when $q_m>(m+1)/8$. Four-bit lanes need more than 20 hits and five-bit lanes need more than 24. At 20 four-bit hits the record ties raw storage. Four-bit aggregate savings of 15–28% require $0.784375\le q_4\le0.9225$. [INT8 identity](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L148) · [Signed range](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L153) · [Ordered block consumer](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L168) · [Byte count](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L175) · [General threshold](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L181) · [Four/five-bit gates](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L185) · [Savings band](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L189) · [Equality and expansion](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L286)

Each 128×256 matrix has 1,024 native K32 blocks, **34,816 raw bytes**. Spike amplitudes are in background standard deviations, with one randomly placed signed spike per block. Crest is mean block peak/RMS before quantization. Each hit count below has denominator 32,768. Positive savings mean fewer bytes.

| Source | Crest | Four-bit hits | Four-bit B | Saving | Five-bit hits | Five-bit B | Saving |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gaussian | 2.35063 | 3,795 | 51,501 | −47.9234% | 7,417 | 51,975 | −49.2848% |
| Laplace | 2.89437 | 7,212 | 48,084 | −38.1089% | 12,815 | 46,577 | −33.7804% |
| Spike 22–24 | 5.49843 | 26,962 | 28,334 | +18.6179% | 31,617 | 27,775 | +20.2235% |
| Spike 27–31 | 5.55550 | 29,554 | 25,742 | +26.0627% | 31,730 | 27,662 | +20.5480% |

Track 12's Gaussian Q8_0 **Huffman** archives saved 2.67–2.93% at 256 weights/tile across two studies. The repository's 32- and 64-weight archives expanded by 8.62% and 2.22%. They paid a per-tile directory and coded scale exponents and signed bytes. Here the four-bit codec pays 22 fixed bytes per block and a literal for each miss. Its measured Gaussian hit rate of 3,795/32,768 explains the larger expansion. [Track 12 measured results](qfn_gdn_undo_spec_and_weight_entropy.md#L163) · [Track 12 BF16 round trip](../MLResearch/LosslessWeightEntropyAndAllocation.lean#L147)

## GPU and format admission

The supplied **2026-12-10** calibration for `llaminar/llaminar@qfn-megakernels`, commit `64d4245054`, gives these per-card ceilings. TP2 RTX 3090 (`sm_86`) streams at **875.3 GB/s** with GDDR6X read-only `.cs`. FP32 FMA is **37.3 TFLOP/s**, INT8 `dp4a` **77.5 TOPS**, IMMA **327.6 TOPS**, and HMMA/BMMA **164.1/162.9 TFLOP/s**. TP4 MI50 (`gfx906`) sustains **806.7 GB/s** HBM2 and **91.85 G-wave64/s** VALU, equivalent to **47.03 TOPS** `v_dot4`, **23.51 TFLOP/s** `fdot2` or **11.76 TFLOP/s** FP32. [Pinned CUDA roofline](https://github.com/llaminar/llaminar/blob/64d4245054/docs/v2/projects/2026-12/QFN_CUDA_SM86_ROOFLINE.md) · [Pinned MI50 roofline](https://github.com/llaminar/llaminar/blob/64d4245054/docs/v2/projects/2026-12/QFN_CODEBOOK_AWARE_ROOFLINE.md)

The supplied revision classifies BF16, Q8_0, UD-Q6_K_XL, UD-Q5_K_XL, UD-Q4_K_XL and IQ4_NL decode at $M=1\ldots16$ as GDDR6X-bound on RTX 3090, with >90% ALU headroom. Their M1 roofline times are **12.50, 7.93, 7.68, 7.54, 7.25 and 6.92 ms**, respectively. Its MI50 candidates are BF16, F32 routers, BF16 indexers/PLE and Q8_0. It places Q6_K, Q4_K, IQ4_NL, IQ4_XS, IQ3_XXS, Q2_0, IQ2_* and IQ1_* on the VALU side. The accessible checkout was `b175b9e5d2`. Its CUDA table labels BF16 M1 FP32, and its MI50 per-codebook table labels Q4_K balanced. The December 10 mix classifications and utilization claim therefore enter as supplied assumptions. Individual kernels still require the gate below. [Earlier CUDA table](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-12/QFN_CUDA_SM86_ROOFLINE.md#L28-L39) · [Earlier MI50 instruction table](https://github.com/llaminar/llaminar/blob/b175b9e5d2b7643b18d6664db358e2bd9be90da0/docs/v2/projects/2026-12/QFN_CODEBOOK_AWARE_ROOFLINE.md#L9-L29)

For register-direct consumption with perfect overlap, $T_{\rm fused}=\max(B_c/BW,(g+d)/R)$. Here $B_c$ is the total compressed traffic, $g$ is GEMV work and $d$ is incremental decode work charged to the same issue resource. **Full hiding** requires $d\le B_c R/BW-g$. **Any strict gain** over a memory-bound raw path requires both $B_c<B_r$ and $d<B_r R/BW-g$. Include existing unpack, scale handling, metadata reads, spills and reduced effective issue rate when applying the gate. Tensor Core TOPS do not price integer bitmap instructions. [Full-hiding proof](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L204) · [Strict admission proof](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L209)

The table uses $p_3=39/40$ for floats and $q_4=28/32$ for Q8_0. Budgets are peak **equivalent operations/weight** on the named FP32 or dot4 roof. The modeled GEMV costs $g=2M$ with shared weight decode. PLE is a gather with $g=0$. The last columns give raw → fused picoseconds/weight for an illustrative $d=8$. Measuring decoder issue time is necessary to assign an actual kernel its equivalent cost.

| Stream | M | Raw → packed B/weight | Spare RTX | Spare MI50 | RTX ps/weight | MI50 ps/weight |
|---|---:|---:|---:|---:|---:|---:|
| BF16 / indexer | 1 | 2 → 1.4 | 57.6595 | 18.4091 | 2.2849 → 1.5995 | 2.4792 → 1.7355 |
| BF16 / indexer | 8 | 2 → 1.4 | 43.6595 | 4.4091 | 2.2849 → 1.5995 | 2.4792 → 2.0408 |
| F32 router | 1 | 4 → 3.4 | 142.8875 | 47.5649 | 4.5699 → 3.8844 | 4.9585 → 4.2147 |
| BF16 PLE gather | — | 2 → 1.4 | 59.6595 | 20.4091 | 2.2849 → 1.5995 | 2.4792 → 1.7355 |
| Q8_0 | 1 | 34/32 → 26/32 | 69.9396 | 45.3681 | 1.2139 → 0.9283 | 1.3171 → 1.0072 |
| Q8_0 | 8 | 34/32 → 26/32 | 55.9396 | 31.3681 | 1.2139 → 0.9283 | 1.3171 → 1.0072 |

At 70% of raw BF16 bytes, a fully eligible stream drops from **12.50 ms to 8.75 ms**. If only a fraction $f$ of that time qualifies, the result is $12.50(1-0.30f)$ ms before any newly exposed costs. The 48×512×2,560 F32 router stream totals **251,658,240 → 213,909,504 B**. Two 12×640×2,560 BF16 indexer projections total **78,643,200 → 55,050,240 B**. For the 320,001,536×160 BF16 PLE bank the footprint is **102,400,491,520 → 71,680,344,064 B** (102.4 → 71.7 GB). Per-token PLE traffic depends on the rows, cache lines and directory entries actually fetched. [BF16 time and budget](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L215) · [Router budgets](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L221) · [Indexer and PLE footprints](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L230)

For 26 B/K32, the exact RTX Q8_0 peak allowance is $77500(26/32)/875.3-2M$ dot-equivalent ops/weight for every $M=1\ldots8$. Fully eligible Q8_0 at M1 would give $7.93\times26/34=6.0641$ ms. The MI50 instruction ledger is tighter. At measured issue efficiencies 0.28/0.55 for M1/M8 and native cost $1+11M$ lane instructions/K32, remaining allowances are **41.04915 / 15.20369 lane instructions/K32**. [RTX Q8 budget](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L240) · [MI50 budgets](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L249)

On a saturated VALU, positive net decode work strictly increases time even if compressed traffic falls to zero. At M8, IQ4_NL uses $57+11\times8$ and Q6_K uses $28+14\times8$ lane instructions/K32. With 55% issue efficiency, **30% fewer bytes plus one extra instruction/K32** gives **1.40151 → 1.41118 ps/weight** and **1.35318 → 1.36285 ps/weight**, respectively. These are modeled counterexamples. All GPU timings above are conditional rooflines. [VALU regression proof](../MLResearch/QFNZeroULPLosslessEntropyWeightDecode.lean#L294)

## Verification

The exhaustive BF16 sweep uses two windows so exponent bytes 0 and 255 each traverse both the compact and literal paths. Integer comparisons preserve signed zeros, subnormals, infinities and NaN payloads. Each INT8 value occupies each of 32 lane positions at all eight widths. K32 scale bytes include signed zero, subnormal, infinity and NaN. Both paths use the same arithmetic order. BF16 values widen by shifting into FP32 and each multiply and add rounds to binary32. Q8_0 uses exact integer dots and binary32 scaled block accumulation. The replay reported **0 differing stored bits and 0 differing FP32 output words** across the exhaustive and matrix tests. [Exhaustive replay](../qfn_zero_ulp_lossless_entropy_weight_experiments.py#L254)

```sh
python3 -B -Werror qfn_zero_ulp_lossless_entropy_weight_experiments.py
export PATH="$HOME/.elan/bin:$PATH"
lake build --wfail MLResearch.QFNZeroULPLosslessEntropyWeightDecode
```
