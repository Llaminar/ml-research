#!/usr/bin/env python3
"""
Extract a comprehensive, machine-readable Real-QFN Activation Characterization Profile
(qfn_empirical_activation_profile.json) from authentic Qwen3.8-Flash-Next-UD-Q4_K_XL
L3, L23, L43 stage dumps for Llaminar/ml-research#1 calibration.
"""
import json
import math
import os
import sys
import numpy as np


OMEGAS_32 = 10000000.0 ** (-np.arange(32, dtype=np.float64) / 32.0)
QSA_SCALE = 0.08838834764831844055


def pcts(arr):
    a = np.asarray(arr, dtype=np.float64).ravel()
    return {
        "mean": round(float(np.mean(a)), 6),
        "p10": round(float(np.percentile(a, 10)), 6),
        "p50": round(float(np.percentile(a, 50)), 6),
        "p90": round(float(np.percentile(a, 90)), 6),
        "max": round(float(np.max(a)), 6),
        "min": round(float(np.min(a)), 6),
    }


def apply_rope64(X, positions, sign=1.0):
    """Apply (sign=+1) or invert (sign=-1) exact QFN split-half RoPE-64 (base=1e7) on coords 0..63."""
    Y = X.astype(np.float64, copy=True)
    ang = (sign * positions[:, None]) * OMEGAS_32[None, :]
    c, s = np.cos(ang), np.sin(ang)
    x0, x1 = X[:, :32].astype(np.float64), X[:, 32:64].astype(np.float64)
    Y[:, :32] = x0 * c - x1 * s
    Y[:, 32:64] = x1 * c + x0 * s
    return Y


def fwht64_blocks(X):
    """Exact orthonormal Sylvester Hadamard H_64 applied to each 64-wide block along the last axis."""
    orig_shape = X.shape
    Y = X.astype(np.float64, copy=True).reshape(-1, 64)
    h = 1
    while h < 64:
        Y = Y.reshape(-1, 64 // (2 * h), 2, h)
        a = Y[:, :, 0, :].copy()
        b = Y[:, :, 1, :].copy()
        Y[:, :, 0, :] = a + b
        Y[:, :, 1, :] = a - b
        Y = Y.reshape(-1, 64)
        h *= 2
    Y *= (1.0 / 8.0)
    return Y.reshape(orig_shape)


def quantize_sym_blocks(X, qmax, block_size=64, hadamard=False):
    """Per-block symmetric quantization (optionally under H_64), returning reconstructed FP64 tensor."""
    W = fwht64_blocks(X) if hadamard else X.astype(np.float64, copy=True)
    orig_shape = W.shape
    B = W.reshape(-1, block_size)
    sc = (np.max(np.abs(B), axis=1, keepdims=True) + 1e-30) / float(qmax)
    Bq = np.clip(np.rint(B / sc), -qmax, qmax) * sc
    Wq = Bq.reshape(orig_shape)
    return fwht64_blocks(Wq) if hadamard else Wq


def svd_profile(X, ks, center=True):
    """Return full SVD cumulative variance at requested ks, participation ratio, and spectral entropy rank."""
    A = X.astype(np.float64)
    if center:
        A = A - A.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(A, compute_uv=False)
    e = sv ** 2
    tot = float(e.sum()) + 1e-30
    p = e / tot
    cum = np.cumsum(p)
    pr = float((tot ** 2) / (float(np.sum(e ** 2)) + 1e-30))
    ent_rank = float(math.exp(-float(np.sum(p * np.log(np.maximum(p, 1e-30))))))
    return {
        "dim": int(X.shape[1]),
        "n_samples": int(X.shape[0]),
        "centered": bool(center),
        "top16_singular_values": [round(float(v), 5) for v in sv[:16]],
        "cum_var_at_k": {str(k): round(float(cum[min(k, len(cum)) - 1]), 6) for k in ks if k <= len(cum)},
        "effective_rank_participation_ratio": round(pr, 3),
        "effective_rank_spectral_entropy": round(ent_rank, 3),
    }


def cosine_lag_stats(X, lags):
    """Mean and median cosine similarity between X[i] and X[i+d] for d in lags."""
    A = X.astype(np.float64)
    norms = np.linalg.norm(A, axis=1, keepdims=True) + 1e-30
    An = A / norms
    out = {}
    for d in lags:
        if d >= len(An):
            continue
        cs = np.sum(An[:-d] * An[d:], axis=1)
        out[str(d)] = {
            "mean": round(float(np.mean(cs)), 5),
            "p50": round(float(np.median(cs)), 5),
            "p90": round(float(np.percentile(cs, 90)), 5),
        }
    return out


def simple_kmeans_clusters(X, W, n_iter=6, seed=42):
    """Group X[I, D] into equal-size-ish clusters (~W vectors/cluster) via mini-batch spherical k-means."""
    I, D = X.shape
    n_c = max(1, I // W)
    rng = np.random.default_rng(seed)
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-30)
    # Use a subsample for speed if huge, here I<=4426 so exact k-means on 256 centroids is <0.3s!
    cent_idx = rng.choice(I, size=n_c, replace=False)
    C = Xn[cent_idx].copy()
    for _ in range(n_iter):
        sims = Xn @ C.T  # [I, n_c]
        assign = np.argmax(sims, axis=1)
        for ci in range(n_c):
            mask = assign == ci
            if np.any(mask):
                v = Xn[mask].mean(axis=0)
                nv = np.linalg.norm(v)
                if nv > 1e-12:
                    C[ci] = v / nv
    assign = np.argmax(Xn @ C.T, axis=1)
    groups = [np.where(assign == ci)[0] for ci in range(n_c)]
    return [g for g in groups if len(g) > 0]


def profile_indexer(layer, d_idx, N_total):
    pk_full = np.fromfile(f"{d_idx}/outputs/pooled_keys.bin", np.float32).reshape(-1, 128)
    pq_full = np.fromfile(f"{d_idx}/outputs/prepared_query.bin", np.float32).reshape(N_total, 4, 128)
    sel_full = np.fromfile(f"{d_idx}/outputs/selected_int32.bin", np.int32).reshape(N_total, 2051)
    I_16k = 4096
    I_4k = 1024
    I_all = N_total // 4

    K = pk_full[:I_16k].astype(np.float64)        # [4096, 128] post-RoPE
    Q = pq_full[:16384].astype(np.float64)        # [16384, 4, 128] post-RoPE
    Q_flat = Q.reshape(-1, 128)

    # Exact inverse RoPE-64 to isolate pre-RoPE semantic geometry!
    # Pool b is rotated at first member position 4*b; query row t is rotated at position t.
    K_pre = apply_rope64(K, np.arange(I_16k, dtype=np.float64) * 4.0, sign=-1.0)
    Q_pre_h0 = apply_rope64(Q[:, 0, :], np.arange(16384, dtype=np.float64), sign=-1.0)
    # All 4 heads pre-RoPE for last 32 queries
    pos_eval = np.arange(16384 - 32, 16384, dtype=np.float64)
    Q_eval = Q[16384 - 32 : 16384]  # [32, 4, 128]
    Q_eval_pre = np.stack([apply_rope64(Q_eval[:, h, :], pos_eval, sign=-1.0) for h in range(4)], axis=1)

    # 1. Norms & magnitudes
    k_l2 = np.linalg.norm(K, axis=1)
    q_l2 = np.linalg.norm(Q_flat, axis=1)
    k_l1 = np.sum(np.abs(K), axis=1)
    q_l1 = np.sum(np.abs(Q_flat), axis=1)
    k_linf = np.max(np.abs(K), axis=1)
    q_linf = np.max(np.abs(Q_flat), axis=1)
    k_crest = k_linf / (k_l2 / math.sqrt(128.0) + 1e-30)

    # Band indices for d=128 (RoPE-64 split-half: pairs t=0..11 fast, t=12..31 slow/quasi-static; NoPE: 64..127)
    idx_rope_hi = list(range(0, 12)) + list(range(32, 44))      # 24 dims (fast at L=64)
    idx_rope_lo = list(range(12, 32)) + list(range(44, 64))     # 40 dims (quasi-static at L=64)
    idx_nope = list(range(64, 128))                              # 64 dims (unrotated)

    def band_energy_split(X):
        e_hi = float(np.mean(np.sum(X[:, idx_rope_hi] ** 2, axis=1)))
        e_lo = float(np.mean(np.sum(X[:, idx_rope_lo] ** 2, axis=1)))
        e_np = float(np.mean(np.sum(X[:, idx_nope] ** 2, axis=1)))
        tot = e_hi + e_lo + e_np + 1e-30
        return {
            "rope_high24_pct": round(100.0 * e_hi / tot, 3),
            "rope_low40_pct": round(100.0 * e_lo / tot, 3),
            "nope64_pct": round(100.0 * e_np / tot, 3),
        }

    ks_idx = [1, 2, 4, 8, 16, 32, 64, 128]
    svd_info = {
        "pooled_keys_post_rope": svd_profile(K, ks_idx),
        "pooled_keys_pre_rope": svd_profile(K_pre, ks_idx),
        "prepared_query_h0_post_rope": svd_profile(Q[::4, 0, :], ks_idx),
        "prepared_query_h0_pre_rope": svd_profile(Q_pre_h0[::4], ks_idx),
        "bands_energy_keys": band_energy_split(K),
        "bands_energy_queries": band_energy_split(Q_flat[::16]),
        "pooled_keys_svd_by_band": {
            "rope_high24_post": svd_profile(K[:, idx_rope_hi], [1, 2, 4, 8, 16, 24]),
            "rope_high24_pre": svd_profile(K_pre[:, idx_rope_hi], [1, 2, 4, 8, 16, 24]),
            "rope_low40_post": svd_profile(K[:, idx_rope_lo], [1, 2, 4, 8, 16, 32, 40]),
            "nope64": svd_profile(K[:, idx_nope], [1, 2, 4, 8, 16, 32, 64]),
        },
    }

    lags = [1, 2, 4, 8, 16, 64]
    cos_info = {
        "pooled_keys_post_rope": cosine_lag_stats(K, lags),
        "pooled_keys_pre_rope": cosine_lag_stats(K_pre, lags),
        "pooled_keys_nope64_only": cosine_lag_stats(K[:, idx_nope], lags),
        "pooled_keys_rope_high24_post": cosine_lag_stats(K[:, idx_rope_hi], lags),
        "pooled_keys_rope_high24_pre": cosine_lag_stats(K_pre[:, idx_rope_hi], lags),
        "pooled_keys_rope_low40_post": cosine_lag_stats(K[:, idx_rope_lo], lags),
        "prepared_query_h0_post_rope": cosine_lag_stats(Q[:, 0, :], lags),
        "prepared_query_h0_pre_rope": cosine_lag_stats(Q_pre_h0, lags),
    }

    # Box geometry for W = 2, 4, 8, 16, 64 at 16K (using last query row 16383 and averaged over 8 late rows)
    q_late = Q_eval[-8:]       # [8, 4, 128]
    q_late_pre = Q_eval_pre[-8:]
    # Exact scores on K[4096]
    scores_16k = np.einsum("mhd,id->mhi", q_late, K)
    scores_16k = np.maximum(scores_16k, 0.0).sum(axis=1) * QSA_SCALE  # [8, 4096]
    s_sorted_16k = np.sort(scores_16k, axis=1)[:, ::-1]
    t512_16k = float(np.mean(s_sorted_16k[:, 511]))
    smax_16k = float(np.mean(s_sorted_16k[:, 0]))

    # Also 4K score CDF (row 4095 on K[:1024])
    q_4k = Q[4095]  # [4, 128]
    sc_4k = np.maximum(K[:I_4k] @ q_4k.T, 0.0).sum(axis=1) * QSA_SCALE
    sc_4k_s = np.sort(sc_4k)[::-1]
    sc_16k_row = scores_16k[-1]
    sc_16k_s = np.sort(sc_16k_row)[::-1]

    def eval_boxes(K_mat, q4_set, groups, t512_ref, smax_ref, band_breakdown=False):
        r_l1s, r_l2s, r_linfs = [], [], []
        caps_all = []
        pruned_fracs = []
        rad_hi_shares, rad_lo_shares, rad_np_shares = [], [], []
        centers = np.empty((len(groups), K_mat.shape[1]), dtype=np.float64)
        radii = np.empty((len(groups), K_mat.shape[1]), dtype=np.float64)
        for gi, g in enumerate(groups):
            sl = K_mat[g]
            lo, hi = sl.min(axis=0), sl.max(axis=0)
            c = 0.5 * (lo + hi)
            r = 0.5 * (hi - lo)
            centers[gi] = c
            radii[gi] = r
            r_l1s.append(float(np.sum(r)))
            r_l2s.append(float(np.linalg.norm(r)))
            r_linfs.append(float(np.max(r)))
        for q4 in q4_set:
            # Exact box cap per head: q.c + |q|.r
            base_dot = centers @ q4.T               # [G, 4]
            rad_dot = radii @ np.abs(q4).T          # [G, 4]
            ub = base_dot + rad_dot
            cap = np.maximum(ub, 0.0).sum(axis=1) * QSA_SCALE
            caps_all.append(cap)
            pruned_fracs.append(float(np.mean(cap < t512_ref)))
            if band_breakdown:
                r_hi = float(np.mean((radii[:, idx_rope_hi] @ np.abs(q4[:, idx_rope_hi]).T).sum(axis=1) * QSA_SCALE))
                r_lo = float(np.mean((radii[:, idx_rope_lo] @ np.abs(q4[:, idx_rope_lo]).T).sum(axis=1) * QSA_SCALE))
                r_np = float(np.mean((radii[:, idx_nope] @ np.abs(q4[:, idx_nope]).T).sum(axis=1) * QSA_SCALE))
                rt = r_hi + r_lo + r_np + 1e-30
                rad_hi_shares.append(r_hi / rt)
                rad_lo_shares.append(r_lo / rt)
                rad_np_shares.append(r_np / rt)
        caps_flat = np.concatenate(caps_all)
        res = {
            "n_boxes": len(groups),
            "r_L1": {"p10": round(float(np.percentile(r_l1s, 10)), 3), "p50": round(float(np.median(r_l1s)), 3), "p90": round(float(np.percentile(r_l1s, 90)), 3)},
            "r_L2": {"p10": round(float(np.percentile(r_l2s, 10)), 3), "p50": round(float(np.median(r_l2s)), 3), "p90": round(float(np.percentile(r_l2s, 90)), 3)},
            "r_Linf": {"p10": round(float(np.percentile(r_linfs, 10)), 3), "p50": round(float(np.median(r_linfs)), 3), "p90": round(float(np.percentile(r_linfs, 90)), 3)},
            "box_cap": {
                "min": round(float(np.min(caps_flat)), 4),
                "p10": round(float(np.percentile(caps_flat, 10)), 4),
                "p50": round(float(np.median(caps_flat)), 4),
                "p90": round(float(np.percentile(caps_flat, 90)), 4),
                "max": round(float(np.max(caps_flat)), 4),
            },
            "ratio_min_cap_to_t512": round(float(np.min(caps_flat) / (t512_ref + 1e-30)), 3),
            "ratio_p50_cap_to_t512": round(float(np.median(caps_flat) / (t512_ref + 1e-30)), 3),
            "ratio_min_cap_to_smax": round(float(np.min(caps_flat) / (smax_ref + 1e-30)), 3),
            "pruned_frac_below_t512": round(float(np.mean(pruned_fracs)), 6),
        }
        if band_breakdown:
            res["box_radius_dot_share_by_band"] = {
                "rope_high24_pct": round(100.0 * float(np.mean(rad_hi_shares)), 2),
                "rope_low40_pct": round(100.0 * float(np.mean(rad_lo_shares)), 2),
                "nope64_pct": round(100.0 * float(np.mean(rad_np_shares)), 2),
            }
        return res

    boxes_chrono_post = {}
    boxes_chrono_pre = {}
    boxes_subspace = {}
    for W in (2, 4, 8, 16, 64):
        groups = [np.arange(b * W, min(I_16k, (b + 1) * W)) for b in range((I_16k + W - 1) // W)]
        boxes_chrono_post[str(W)] = eval_boxes(K, q_late, groups, t512_16k, smax_16k, band_breakdown=True)
        # Pre-RoPE (unrotated keys & queries, ignoring relative RoPE to isolate RoPE vs semantic spread!)
        sc_pre = np.maximum(np.einsum("mhd,id->mhi", q_late_pre, K_pre), 0.0).sum(axis=1) * QSA_SCALE
        t512_pre = float(np.mean(np.sort(sc_pre, axis=1)[:, ::-1][:, 511]))
        smax_pre = float(np.mean(np.max(sc_pre, axis=1)))
        boxes_chrono_pre[str(W)] = eval_boxes(K_pre, q_late_pre, groups, t512_pre, smax_pre, band_breakdown=True)

    # Subspace-only boxes at W=16 (NoPE-64 only, LowFreq+NoPE-104 only) AND non-chronological k-means W=16!
    g16 = [np.arange(b * 16, min(I_16k, (b + 1) * 16)) for b in range(I_16k // 16)]
    # NoPE-64 only score & box
    sc_np = np.maximum(np.einsum("mhd,id->mhi", q_late[:, :, idx_nope], K[:, idx_nope]), 0.0).sum(axis=1) * QSA_SCALE
    t512_np = float(np.mean(np.sort(sc_np, axis=1)[:, ::-1][:, 511]))
    smax_np = float(np.mean(np.max(sc_np, axis=1)))
    boxes_subspace["W16_chrono_nope64_only"] = eval_boxes(K[:, idx_nope], q_late[:, :, idx_nope], g16, t512_np, smax_np)
    # Low-freq RoPE-40 + NoPE-64 (104 dims)
    idx_104 = idx_rope_lo + idx_nope
    sc_104 = np.maximum(np.einsum("mhd,id->mhi", q_late[:, :, idx_104], K[:, idx_104]), 0.0).sum(axis=1) * QSA_SCALE
    t512_104 = float(np.mean(np.sort(sc_104, axis=1)[:, ::-1][:, 511]))
    smax_104 = float(np.mean(np.max(sc_104, axis=1)))
    boxes_subspace["W16_chrono_lowfreq40_plus_nope64"] = eval_boxes(K[:, idx_104], q_late[:, :, idx_104], g16, t512_104, smax_104)
    # Non-chronological k-means clustering (post-RoPE 128D and NoPE-64)
    km_post = simple_kmeans_clusters(K, W=16)
    boxes_subspace["W16_kmeans_post_rope_128d"] = eval_boxes(K, q_late, km_post, t512_16k, smax_16k, band_breakdown=True)
    km_nope = simple_kmeans_clusters(K[:, idx_nope], W=16)
    boxes_subspace["W16_kmeans_nope64_only"] = eval_boxes(K[:, idx_nope], q_late[:, :, idx_nope], km_nope, t512_np, smax_np)

    # Phase 2A per-pool INT8 quantization screen check (positive signal check!)
    k_absmax = np.max(np.abs(K), axis=1, keepdims=True) + 1e-30
    k_sc = k_absmax / 127.0
    k_q = np.clip(np.rint(K / k_sc), -127, 127) * k_sc
    k_err = np.abs(K - k_q)  # [4096, 128]
    k_err_l2 = np.linalg.norm(k_err, axis=1)
    # Exact Phase 2A two-sided INT8 band on q_late[-1]
    q0 = q_late[-1]  # [4, 128]
    q0_l2 = np.linalg.norm(q0, axis=1)
    dots_q = k_q @ q0.T  # [4096, 4]
    # L2 residual bound per head: ||q_h||_2 * ||e_i||_2 (or tighter per-coord |q_h|.|e_i|!)
    rad_l2 = k_err_l2[:, None] * q0_l2[None, :]
    rad_box = (0.5 * k_sc) * np.sum(np.abs(q0), axis=1)[None, :]  # exact half-step bound |e_j| <= sc/2
    rad_tight = np.minimum(rad_l2, rad_box)
    lo_sc = np.maximum(dots_q - rad_tight, 0.0).sum(axis=1) * QSA_SCALE
    hi_sc = np.maximum(dots_q + rad_tight, 0.0).sum(axis=1) * QSA_SCALE
    t_L = float(np.sort(lo_sc)[::-1][511])
    t_H = float(np.sort(hi_sc)[::-1][511])
    def_out = float(np.mean(hi_sc < t_L))
    def_in = float(np.mean(lo_sc >= t_H))
    ambig = 1.0 - def_out - def_in
    # Also INT4 (M=7) half-step
    k_sc4 = k_absmax / 7.0
    k_q4 = np.clip(np.rint(K / k_sc4), -7, 7) * k_sc4
    k_err4_l2 = np.linalg.norm(K - k_q4, axis=1)
    dots_q4 = k_q4 @ q0.T
    rad4_tight = np.minimum(k_err4_l2[:, None] * q0_l2[None, :], (0.5 * k_sc4) * np.sum(np.abs(q0), axis=1)[None, :])
    lo_sc4 = np.maximum(dots_q4 - rad4_tight, 0.0).sum(axis=1) * QSA_SCALE
    hi_sc4 = np.maximum(dots_q4 + rad4_tight, 0.0).sum(axis=1) * QSA_SCALE
    t_L4 = float(np.sort(lo_sc4)[::-1][511])
    t_H4 = float(np.sort(hi_sc4)[::-1][511])
    def_out4 = float(np.mean(hi_sc4 < t_L4))
    def_in4 = float(np.mean(lo_sc4 >= t_H4))
    ambig4 = 1.0 - def_out4 - def_in4

    # Track 56 live probe: Cross-row ambiguity union u = |U_r Ambig_r| / I across 128 contiguous late prefill queries
    Q_amb = Q[16384 - 128 : 16384]  # [128, 4, 128]
    q_amb_positions = np.arange(16384 - 128, 16384, dtype=np.int64)
    k_l2_all = np.linalg.norm(K, axis=1)           # [4096]
    kq_l2_all = np.linalg.norm(k_q, axis=1)        # [4096]
    k_sc_flat = k_sc[:, 0]                         # [4096]

    # Symmetric INT8 quantization of Q_amb per (row, head)
    q_absmax = np.max(np.abs(Q_amb), axis=2, keepdims=True) + 1e-30
    q_sc = q_absmax / 127.0
    Q_amb_q = np.clip(np.rint(Q_amb / q_sc), -127, 127) * q_sc
    Q_amb_err = Q_amb - Q_amb_q                    # [128, 4, 128]

    # Precompute exact FP32 reference scores and proxy dots for all 128 rows x 4096 pools
    exact_dots_all = np.einsum("mhd,id->mhi", Q_amb, K)
    exact_scores_all = np.maximum(exact_dots_all, 0.0).sum(axis=1) * QSA_SCALE   # [128, 4096]
    dots_fp32q_k8 = np.einsum("mhd,id->mhi", Q_amb, k_q)                         # [128, 4, 4096]
    dots_q8_k8 = np.einsum("mhd,id->mhi", Q_amb_q, k_q)                          # [128, 4, 4096]

    # Per-head error radii
    q_l2_m = np.linalg.norm(Q_amb, axis=2)         # [128, 4]
    qq_l2_m = np.linalg.norm(Q_amb_q, axis=2)      # [128, 4]
    qe_l2_m = np.linalg.norm(Q_amb_err, axis=2)    # [128, 4]
    q_l1_m = np.sum(np.abs(Q_amb), axis=2)         # [128, 4]

    # Mode 1: FP32 Q x INT8 K (per-head)
    rad_m1 = np.minimum(
        q_l2_m[:, :, None] * k_err_l2[None, None, :],
        0.5 * q_l1_m[:, :, None] * k_sc_flat[None, None, :],
    )
    lo_m1 = np.maximum(dots_fp32q_k8 - rad_m1, 0.0).sum(axis=1) * QSA_SCALE
    hi_m1 = np.maximum(dots_fp32q_k8 + rad_m1, 0.0).sum(axis=1) * QSA_SCALE

    # Mode 2: Q8 Q x INT8 K (per-head zero-cross-term bilinear bound)
    rad_m2 = np.minimum(
        q_l2_m[:, :, None] * k_err_l2[None, None, :] + qe_l2_m[:, :, None] * kq_l2_all[None, None, :],
        qq_l2_m[:, :, None] * k_err_l2[None, None, :] + qe_l2_m[:, :, None] * k_l2_all[None, None, :],
    )
    rad_m2 = np.minimum(
        rad_m2,
        0.5 * q_l1_m[:, :, None] * k_sc_flat[None, None, :] + qe_l2_m[:, :, None] * kq_l2_all[None, None, :],
    )
    lo_m2 = np.maximum(dots_q8_k8 - rad_m2, 0.0).sum(axis=1) * QSA_SCALE
    hi_m2 = np.maximum(dots_q8_k8 + rad_m2, 0.0).sum(axis=1) * QSA_SCALE

    # Mode 3: Q8 Q x INT8 K with Track 50 exact 16-subset joint 4-head ReLU envelope
    lo_m3 = np.zeros((128, I_16k), dtype=np.float64)
    hi_m3 = np.zeros((128, I_16k), dtype=np.float64)
    for mask in range(1, 16):
        heads = [h for h in range(4) if (mask >> h) & 1]
        q_s = Q_amb[:, heads, :].sum(axis=1)           # [128, 128]
        qq_s = Q_amb_q[:, heads, :].sum(axis=1)
        qe_s = Q_amb_err[:, heads, :].sum(axis=1)
        dot_s = dots_q8_k8[:, heads, :].sum(axis=1)    # [128, 4096]
        qs_l2 = np.linalg.norm(q_s, axis=1)            # [128]
        qqs_l2 = np.linalg.norm(qq_s, axis=1)
        qes_l2 = np.linalg.norm(qe_s, axis=1)
        qs_l1 = np.sum(np.abs(q_s), axis=1)
        r_s = np.minimum(
            qs_l2[:, None] * k_err_l2[None, :] + qes_l2[:, None] * kq_l2_all[None, :],
            qqs_l2[:, None] * k_err_l2[None, :] + qes_l2[:, None] * k_l2_all[None, :],
        )
        r_s = np.minimum(
            r_s,
            0.5 * qs_l1[:, None] * k_sc_flat[None, :] + qes_l2[:, None] * kq_l2_all[None, :],
        )
        lo_m3 = np.maximum(lo_m3, (dot_s - r_s) * QSA_SCALE)
        hi_m3 = np.maximum(hi_m3, (dot_s + r_s) * QSA_SCALE)

    def summarize_cross_row_ambiguity(lo_mat, hi_mat):
        # Strictly causal pool visibility per row: pools 0 .. (pos + 1)//4 - 1
        vis_counts = (q_amb_positions + 1) // 4
        ambig_masks = np.zeros((128, I_16k), dtype=bool)
        row_def_out, row_def_in, row_ambig, row_hw = [], [], [], []
        sound_violations = 0
        for r in range(128):
            nv = int(vis_counts[r])
            lo_r = lo_mat[r, :nv]
            hi_r = hi_mat[r, :nv]
            ex_r = exact_scores_all[r, :nv]
            if np.any(ex_r < lo_r - 1e-9) or np.any(ex_r > hi_r + 1e-9):
                sound_violations += 1
            tL = float(np.partition(lo_r, nv - 512)[nv - 512])
            tH = float(np.partition(hi_r, nv - 512)[nv - 512])
            d_out = hi_r < tL
            d_in = lo_r > tH
            amb = ~(d_out | d_in)
            ambig_masks[r, :nv] = amb
            row_def_out.append(float(np.mean(d_out)))
            row_def_in.append(float(np.mean(d_in)))
            row_ambig.append(float(np.mean(amb)))
            row_hw.append(float(np.mean(0.5 * (hi_r - lo_r))))
        by_bq = {}
        for Bq in (2, 4, 8, 16, 32):
            u_fracs, active_means, m1_shares, m24_shares, m5p_shares = [], [], [], [], []
            for start in range(0, 128 - Bq + 1, Bq):
                nv_max = int(vis_counts[start + Bq - 1])
                sub = ambig_masks[start : start + Bq, :nv_max]
                mult = sub.sum(axis=0)
                u_cnt = int(np.count_nonzero(mult > 0))
                u_fracs.append(u_cnt / float(nv_max))
                if u_cnt > 0:
                    active_means.append(float(mult.sum()) / float(u_cnt))
                    m1_shares.append(float(np.count_nonzero(mult == 1)) / float(u_cnt))
                    m24_shares.append(float(np.count_nonzero((mult >= 2) & (mult <= 4))) / float(u_cnt))
                    m5p_shares.append(float(np.count_nonzero(mult >= 5)) / float(u_cnt))
                else:
                    active_means.append(0.0)
                    m1_shares.append(0.0)
                    m24_shares.append(0.0)
                    m5p_shares.append(0.0)
            u_mean = float(np.mean(u_fracs))
            a_mean = float(np.mean(row_ambig))
            by_bq[f"Bq={Bq}"] = {
                "union_ambig_u_pct": round(100.0 * u_mean, 2),
                "mean_row_ambig_a_pct": round(100.0 * a_mean, 2),
                "mean_active_rows_per_union_pool": round(float(np.mean(active_means)), 3),
                "multiplicity_share_pct": {
                    "m_eq_1": round(100.0 * float(np.mean(m1_shares)), 2),
                    "m_2_to_4": round(100.0 * float(np.mean(m24_shares)), 2),
                    "m_ge_5": round(100.0 * float(np.mean(m5p_shares)), 2),
                },
                "eff_bytes_per_pool_packed134": round(134.0 + 512.0 * u_mean, 2),
                "eff_bytes_per_pool_aligned136": round(136.0 + 512.0 * u_mean, 2),
                "hbm_ratio_vs_fp32_aligned136": round(512.0 / (136.0 + 512.0 * u_mean), 3),
                "beats_aligned136_hbm_cutoff_73_44pct": bool(u_mean < 47.0 / 64.0),
                "dense_to_sparse_refine_compute_ratio": round(u_mean / (a_mean + 1e-30), 3),
            }
        return {
            "soundness_violations": int(sound_violations),
            "mean_row_def_out_pct": round(100.0 * float(np.mean(row_def_out)), 2),
            "mean_row_def_in_pct": round(100.0 * float(np.mean(row_def_in)), 2),
            "mean_row_ambig_pct": round(100.0 * float(np.mean(row_ambig)), 2),
            "mean_band_halfwidth": round(float(np.mean(row_hw)), 5),
            "by_tile_size": by_bq,
        }

    cross_row_ambig = {
        "n_contiguous_rows": 128,
        "fp32_q_int8_k_per_head": summarize_cross_row_ambiguity(lo_m1, hi_m1),
        "q8_q_int8_k_per_head": summarize_cross_row_ambiguity(lo_m2, hi_m2),
        "q8_q_int8_k_joint16_relu": summarize_cross_row_ambiguity(lo_m3, hi_m3),
    }

    # Track 58 live probe: exact ||e_k||_2 vs box-diagonal tightening, descending-hi dyn_tL suffix skip,
    # and zero-divergence 4-head FP32-prefix + Q8-suffix early exit on the 128 late contiguous queries
    box_diag_l2 = np.sqrt(128.0) * (0.5 * k_sc_flat)
    rms_box_over_exact = float(np.sqrt(np.mean(box_diag_l2 ** 2)) / (np.sqrt(np.mean(k_err_l2 ** 2)) + 1e-30))
    dyn_static_dots, dyn_actual_dots, dyn_suffix_skips, dyn_head_exits = [], [], [], []
    dyn_parity_mismatches = 0
    vis_counts_t58 = (q_amb_positions + 1) // 4
    for r in range(0, 128, 4):  # sample 32 rows across the 128-row window
        nv = int(vis_counts_t58[r])
        lo_r = lo_m2[r, :nv]
        hi_r = hi_m2[r, :nv]
        tL0 = float(np.partition(lo_r, nv - 512)[nv - 512])
        tH0 = float(np.partition(hi_r, nv - 512)[nv - 512])
        def_in_idx = np.flatnonzero(lo_r > tH0)
        amb_idx = np.flatnonzero((hi_r >= tL0) & (lo_r <= tH0))
        dyn_static_dots.append(int(4 * len(amb_idx)))
        live_scores = list(exact_scores_all[r, def_in_idx])
        order = amb_idx[np.argsort(-hi_r[amb_idx], kind="mergesort")]
        tL_live = tL0
        if len(live_scores) >= 512:
            live_scores.sort(reverse=True)
            live_scores = live_scores[:512]
            tL_live = max(tL_live, live_scores[-1])
        dots_used = 0
        suffix_skipped = 0
        head_early_exited = 0
        hi_head_r = np.maximum(dots_q8_k8[r, :, :nv] + rad_m2[r, :, :nv], 0.0)
        ex_head_r = np.maximum(exact_dots_all[r, :, :nv], 0.0)
        for pos_i, p_id in enumerate(order):
            if hi_r[p_id] < tL_live:
                suffix_skipped = len(order) - pos_i
                break
            acc = 0.0
            exited = False
            for h in range(4):
                acc += float(ex_head_r[h, p_id])
                dots_used += 1
                if h < 3:
                    rem_hi = float(hi_head_r[h + 1 :, p_id].sum())
                    if (acc + rem_hi) * QSA_SCALE < tL_live:
                        head_early_exited += 1
                        exited = True
                        break
            if not exited:
                sc_p = acc * QSA_SCALE
                if len(live_scores) < 512:
                    live_scores.append(sc_p)
                    if len(live_scores) == 512:
                        live_scores.sort(reverse=True)
                        tL_live = max(tL_live, live_scores[-1])
                elif sc_p > live_scores[-1]:
                    live_scores[-1] = sc_p
                    live_scores.sort(reverse=True)
                    tL_live = max(tL_live, live_scores[-1])
        ref_t512 = float(np.partition(exact_scores_all[r, :nv], nv - 512)[nv - 512])
        if len(live_scores) != 512 or abs(live_scores[-1] - ref_t512) > 1e-6:
            dyn_parity_mismatches += 1
        dyn_actual_dots.append(dots_used)
        dyn_suffix_skips.append(suffix_skipped)
        dyn_head_exits.append(head_early_exited)

    dynamic_refine_probe = {
        "n_sampled_rows": len(dyn_static_dots),
        "box_diag_to_exact_residual_l2_rms_ratio": round(rms_box_over_exact, 4),
        "static_ambig_head_dots_mean": round(float(np.mean(dyn_static_dots)), 1),
        "dynamic_head_dots_mean": round(float(np.mean(dyn_actual_dots)), 1),
        "head_dot_reduction_pct": round(
            100.0 * (1.0 - float(np.sum(dyn_actual_dots)) / max(1.0, float(np.sum(dyn_static_dots)))), 2
        ),
        "suffix_pools_skipped_mean": round(float(np.mean(dyn_suffix_skips)), 1),
        "partial_head_early_exits_mean": round(float(np.mean(dyn_head_exits)), 1),
        "parity_mismatches": dyn_parity_mismatches,
    }

    # Top-512 Jaccard overlap across adjacent prefill queries (rows 16256..16383 -> 128 late prefill rows!)
    late_sel = sel_full[16384 - 128 : 16384]  # [128, 2051]
    pool_sets = [set(int(x) // 4 for x in row[:2048:4]) for row in late_sel]
    jacc = {}
    for d in (1, 2, 4, 8, 16, 32):
        js, ovs = [], []
        for i in range(len(pool_sets) - d):
            inter = len(pool_sets[i] & pool_sets[i + d])
            union = len(pool_sets[i] | pool_sets[i + d])
            js.append(inter / union)
            ovs.append(inter / 512.0)
        jacc[str(d)] = {
            "jaccard_mean": round(float(np.mean(js)), 4),
            "jaccard_p50": round(float(np.median(js)), 4),
            "overlap_frac_mean": round(float(np.mean(ovs)), 4),
        }
    window_union = {}
    for M in (4, 8, 16, 32):
        ratios, u_sizes = [], []
        for i in range(0, len(pool_sets) - M + 1, M):
            u = set().union(*pool_sets[i : i + M])
            u_sizes.append(len(u))
            ratios.append((M * 512.0) / len(u))
        window_union[f"M={M}"] = {
            "mean_union_pools": round(float(np.mean(u_sizes)), 1),
            "kv_reuse_factor_M512_over_U": round(float(np.mean(ratios)), 3),
        }

    return {
        "norms_and_magnitudes_16k": {
            "q_L2": pcts(q_l2),
            "k_L2": pcts(k_l2),
            "q_L1": pcts(q_l1),
            "k_L1": pcts(k_l1),
            "q_Linf": pcts(q_linf),
            "k_Linf": pcts(k_linf),
            "k_crest_factor": pcts(k_crest),
        },
        "svd_and_band_structure": svd_info,
        "consecutive_cosine_similarity": cos_info,
        "box_geometry_16k_chronological_post_rope": boxes_chrono_post,
        "box_geometry_16k_chronological_pre_rope": boxes_chrono_pre,
        "box_geometry_16k_subspace_and_clustered_W16": boxes_subspace,
        "per_pool_int8_int4_exact_screening_16k": {
            "int8_exact_screen": {
                "def_out_pct": round(100.0 * def_out, 2),
                "def_in_pct": round(100.0 * def_in, 2),
                "ambig_pct": round(100.0 * ambig, 2),
                "mean_band_halfwidth": round(float(np.mean(0.5 * (hi_sc - lo_sc))), 5),
                "t_L": round(t_L, 4), "t_H": round(t_H, 4),
            },
            "int4_exact_screen": {
                "def_out_pct": round(100.0 * def_out4, 2),
                "def_in_pct": round(100.0 * def_in4, 2),
                "ambig_pct": round(100.0 * ambig4, 2),
                "mean_band_halfwidth": round(float(np.mean(0.5 * (hi_sc4 - lo_sc4))), 5),
                "t_L": round(t_L4, 4), "t_H": round(t_H4, 4),
            },
        },
        "score_cdf": {
            "4k_I1024": {
                "min": round(float(sc_4k_s[-1]), 4),
                "p10": round(float(np.percentile(sc_4k, 10)), 4),
                "p50": round(float(np.percentile(sc_4k, 50)), 4),
                "p90": round(float(np.percentile(sc_4k, 90)), 4),
                "p99": round(float(np.percentile(sc_4k, 99)), 4),
                "s_512": round(float(sc_4k_s[511]), 4),
                "s_513": round(float(sc_4k_s[512]), 4),
                "s_1": round(float(sc_4k_s[0]), 4),
            },
            "16k_I4096": {
                "min": round(float(sc_16k_s[-1]), 4),
                "p10": round(float(np.percentile(sc_16k_row, 10)), 4),
                "p50": round(float(np.percentile(sc_16k_row, 50)), 4),
                "p90": round(float(np.percentile(sc_16k_row, 90)), 4),
                "p99": round(float(np.percentile(sc_16k_row, 99)), 4),
                "s_512": round(float(sc_16k_s[511]), 4),
                "s_513": round(float(sc_16k_s[512]), 4),
                "s_64": round(float(sc_16k_s[63]), 4),
                "s_1": round(float(sc_16k_s[0]), 4),
            },
        },
        "adjacent_query_top512_overlap_16k": {
            "pairwise_by_lag": jacc,
            "contiguous_window_union": window_union,
        },
        "cross_row_ambiguity_union_16k": cross_row_ambig,
        "dynamic_refine_and_head_exit_16k": dynamic_refine_probe,
    }


def profile_main_attention(layer, d_att, d_kv, d_idx, N_total):
    Q_all = np.fromfile(f"{d_att}/inputs/query.bin", np.float32).reshape(N_total, 24, 256)
    K_all = np.fromfile(f"{d_kv}/inputs/K.bin", np.float32).reshape(-1, 2, 256)[:N_total]
    V_all = np.fromfile(f"{d_kv}/inputs/V.bin", np.float32).reshape(-1, 2, 256)[:N_total]
    sel_all = np.fromfile(f"{d_idx}/outputs/selected_int32.bin", np.int32).reshape(N_total, 2051)

    N = 16384
    K0 = K_all[:N, 0, :].astype(np.float64)
    V0 = V_all[:N, 0, :].astype(np.float64)
    Q0 = Q_all[:N, :12, :].astype(np.float64)
    U0 = Q0 / 16.0
    K0_pre = apply_rope64(K0, np.arange(N, dtype=np.float64), sign=-1.0)

    # Norms & value spread
    q_l2 = np.linalg.norm(Q0[::16].reshape(-1, 256), axis=1)
    u_l2 = q_l2 / 16.0
    k_l2 = np.linalg.norm(K0, axis=1)
    v_l2 = np.linalg.norm(V0, axis=1)
    S_V_coords = V0.max(axis=0) - V0.min(axis=0)
    # Per-64-token block D_V
    V_blks = V0.reshape(N // 64, 64, 256)
    D_V_blks = np.max(np.abs(V_blks - V_blks.mean(axis=1, keepdims=True)), axis=(1, 2))

    # Global SVD & per-64-token-block SVD of K and V
    ks_256 = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    k_svd_global_post = svd_profile(K0[::2], ks_256)
    k_svd_global_pre = svd_profile(K0_pre[::2], ks_256)
    v_svd_global = svd_profile(V0[::2], ks_256)

    # Average per-64-token-block SVD across 64 evenly spaced blocks
    blk_k_cum = {k: [] for k in (1, 2, 4, 8, 16, 32, 64)}
    blk_v_cum = {k: [] for k in (1, 2, 4, 8, 16, 32, 64)}
    blk_k_pr, blk_v_pr = [], []
    for bi in range(0, N // 64, 4):
        Kb = K0[bi * 64 : (bi + 1) * 64]
        Vb = V0[bi * 64 : (bi + 1) * 64]
        sk = svd_profile(Kb, [1, 2, 4, 8, 16, 32, 64])
        sv = svd_profile(Vb, [1, 2, 4, 8, 16, 32, 64])
        blk_k_pr.append(sk["effective_rank_participation_ratio"])
        blk_v_pr.append(sv["effective_rank_participation_ratio"])
        for k in blk_k_cum:
            blk_k_cum[k].append(sk["cum_var_at_k"][str(k)])
            blk_v_cum[k].append(sv["cum_var_at_k"][str(k)])

    # RoPE-64 vs NoPE-192 energy split
    idx_r_hi = list(range(0, 12)) + list(range(32, 44))
    idx_r_lo = list(range(12, 32)) + list(range(44, 64))
    idx_np192 = list(range(64, 256))
    def main_band_e(X):
        e1 = float(np.mean(np.sum(X[:, idx_r_hi] ** 2, axis=1)))
        e2 = float(np.mean(np.sum(X[:, idx_r_lo] ** 2, axis=1)))
        e3 = float(np.mean(np.sum(X[:, idx_np192] ** 2, axis=1)))
        t = e1 + e2 + e3 + 1e-30
        return {"rope_high24_pct": round(100*e1/t, 2), "rope_low40_pct": round(100*e2/t, 2), "nope192_pct": round(100*e3/t, 2)}

    # Evaluate logits, softmax concentration, logit gaps, QSA mass recall, and 12-head GQA correlation
    # Sample 32 late queries at 16K (16352..16383) and 32 queries at 4K (4064..4095)
    def eval_attention_horizon(end_pos, n_rows=32):
        rows = np.arange(end_pos - n_rows, end_pos)
        gaps_all = []
        pct_gt = {th: [] for th in (6.0, 10.0, 14.0, 17.33, 21.5, 40.0)}
        alpha_tok0, alpha_tok0_3 = [], []
        topk_mass = {k: [] for k in (1, 4, 16, 64, 256, 512, 2048)}
        exp_H, S2_vals = [], []
        qsa_mass_captured = []
        gqa_logit_corrs = []
        gqa_q_cos = []
        gqa_top16_jacc = []
        gqa_top64_jacc = []
        gqa_union_ratios = {16: [], 64: [], 256: []}

        for pos in rows:
            u = U0[pos]                # [12, 256]
            kv = K0[: pos + 1]         # [pos+1, 256]
            L = u @ kv.T               # [12, pos+1]
            m = L.max(axis=1, keepdims=True)
            G = m - L                  # logit gap >= 0
            gaps_all.append(G[:, ::4].ravel())
            for th in pct_gt:
                pct_gt[th].append(float(np.mean(G > th)))
            w = np.exp(-G)
            p = w / w.sum(axis=1, keepdims=True)
            alpha_tok0.append(p[:, 0])
            alpha_tok0_3.append(p[:, :4].sum(axis=1))
            H = -(p * np.log(np.maximum(p, 1e-30))).sum(axis=1)
            exp_H.append(np.exp(H))
            S2_vals.append((np.sqrt(p).sum(axis=1)) ** 2)
            ps = np.sort(p, axis=1)[:, ::-1]
            cs = np.cumsum(ps, axis=1)
            for k in topk_mass:
                if k <= pos + 1:
                    topk_mass[k].append(cs[:, k - 1])
            # Exact mass captured by native QSA selected tokens
            sel_ids = sel_all[pos]
            cnt = 2048 if (pos + 1) >= 2052 else (pos + 1)
            valid_sel = sel_ids[:cnt]
            qsa_mass_captured.append(p[:, valid_sel].sum(axis=1))

            # 12-head cross-head correlation (compute on every 4th row for speed)
            if pos % 4 == 0:
                Lc = L - L.mean(axis=1, keepdims=True)
                Ln = Lc / (np.linalg.norm(Lc, axis=1, keepdims=True) + 1e-30)
                corr_mat = Ln @ Ln.T
                triu = corr_mat[np.triu_indices(12, k=1)]
                gqa_logit_corrs.append(triu)
                un = u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-30)
                qcos = (un @ un.T)[np.triu_indices(12, k=1)]
                gqa_q_cos.append(qcos)
                top256_ids = np.argpartition(-L, 256, axis=1)[:, :256]
                # Sort top 256 accurately per head
                ord_ids = []
                for h in range(12):
                    idx_h = top256_ids[h]
                    idx_h = idx_h[np.argsort(-L[h, idx_h])]
                    ord_ids.append(idx_h)
                for K_u in (16, 64, 256):
                    u_set = set().union(*(set(x[:K_u].tolist()) for x in ord_ids))
                    gqa_union_ratios[K_u].append(len(u_set) / (12.0 * K_u))
                s16 = [set(x[:16].tolist()) for x in ord_ids]
                s64 = [set(x[:64].tolist()) for x in ord_ids]
                for i in range(12):
                    for j in range(i + 1, 12):
                        gqa_top16_jacc.append(len(s16[i] & s16[j]) / len(s16[i] | s16[j]))
                        gqa_top64_jacc.append(len(s64[i] & s64[j]) / len(s64[i] | s64[j]))

        g_flat = np.concatenate(gaps_all)
        return {
            "n_context": int(end_pos),
            "logit_gap_max_minus_s": {
                "p1": round(float(np.percentile(g_flat, 1)), 3),
                "p5": round(float(np.percentile(g_flat, 5)), 3),
                "p10": round(float(np.percentile(g_flat, 10)), 3),
                "p25": round(float(np.percentile(g_flat, 25)), 3),
                "p50": round(float(np.percentile(g_flat, 50)), 3),
                "p75": round(float(np.percentile(g_flat, 75)), 3),
                "p90": round(float(np.percentile(g_flat, 90)), 3),
                "p99": round(float(np.percentile(g_flat, 99)), 3),
                "max": round(float(np.max(g_flat)), 3),
                "pct_keys_gap_gt": {str(th): round(100.0 * float(np.mean(vals)), 4) for th, vals in pct_gt.items()},
            },
            "softmax_concentration": {
                "alpha_tok0": pcts(np.concatenate(alpha_tok0)),
                "alpha_tok0_to_3": pcts(np.concatenate(alpha_tok0_3)),
                "effective_support_exp_H": pcts(np.concatenate(exp_H)),
                "renyi_half_S2": pcts(np.concatenate(S2_vals)),
                "cum_mass_in_top_k": {
                    str(k): {
                        "p10": round(float(np.percentile(np.concatenate(v), 10)), 4),
                        "p50": round(float(np.percentile(np.concatenate(v), 50)), 4),
                        "p90": round(float(np.percentile(np.concatenate(v), 90)), 4),
                    } for k, v in topk_mass.items() if v
                },
                "qsa_selected_2048_mass_captured": pcts(np.concatenate(qsa_mass_captured)),
            },
            "gqa_12head_cross_head": {
                "pairwise_logit_pearson_corr": pcts(np.concatenate(gqa_logit_corrs)),
                "pairwise_query_cosine": pcts(np.concatenate(gqa_q_cos)),
                "pairwise_top16_jaccard": pcts(gqa_top16_jacc),
                "pairwise_top64_jaccard": pcts(gqa_top64_jacc),
                "union_over_12K_ratio": {f"top{k}": round(float(np.mean(v)), 4) for k, v in gqa_union_ratios.items()},
            },
        }

    # Track 57 live probe: Per-head V-mean centering (v_j - mu_V) & real-QFN main-V compression
    V_cal = V0[: N // 2]                           # [8192, 256] calibration prefix
    V_eval = V0[N // 2 :]                          # [8192, 256] held-out evaluation suffix
    mu_cal = V_cal.mean(axis=0, keepdims=True)     # [1, 256]
    mu_eval = V_eval.mean(axis=0, keepdims=True)   # [1, 256]
    V_blk_means = V0.reshape(N // 64, 64, 256).mean(axis=1, keepdims=True)  # [256, 1, 256]
    V_blk_centered = (V0.reshape(N // 64, 64, 256) - V_blk_means).reshape(N, 256)
    V_blk_means_rep = np.repeat(V_blk_means[:, 0, :], 64, axis=0)

    eval_sq_mean = float(np.mean(np.sum(V_eval ** 2, axis=1)))
    mu_eval_sq = float(np.sum(mu_eval ** 2))
    shift_sq = float(np.sum((mu_eval - mu_cal) ** 2))
    eval_cal_c = V_eval - mu_cal
    eval_opt_c = V_eval - mu_eval
    eval_blk_c = V_blk_centered[N // 2 :]

    v_linf_eval = np.max(np.abs(V_eval), axis=1) + 1e-30
    S_V_raw_max = float(np.max(V_eval.max(axis=0) - V_eval.min(axis=0)))
    S_V_cal_max = float(np.max(eval_cal_c.max(axis=0) - eval_cal_c.min(axis=0)))

    # Reconstruct candidate quantized V tensors (exact K held in FP64 to isolate V quantization error!)
    V_codecs = {
        "int8_k64_uncentered": quantize_sym_blocks(V0, 127, block_size=64, hadamard=False),
        "int8_k64_static_cal_centered": quantize_sym_blocks(V0 - mu_cal, 127, block_size=64, hadamard=False) + mu_cal,
        "int8_k64_block64_centered": quantize_sym_blocks(V_blk_centered, 127, block_size=64, hadamard=False) + V_blk_means_rep,
        "int4_k64_uncentered": quantize_sym_blocks(V0, 7, block_size=64, hadamard=False),
        "int4_k64_static_cal_centered": quantize_sym_blocks(V0 - mu_cal, 7, block_size=64, hadamard=False) + mu_cal,
        "h64_int4_uncentered": quantize_sym_blocks(V0, 7, block_size=64, hadamard=True),
        "h64_int4_static_cal_centered": quantize_sym_blocks(V0 - mu_cal, 7, block_size=64, hadamard=True) + mu_cal,
        "h64_int4_block64_centered": quantize_sym_blocks(V_blk_centered, 7, block_size=64, hadamard=True) + V_blk_means_rep,
    }

    # Evaluate exact softmax output error on 24 late 16K queries (both QSA-2048 selected and full-16K prefix)
    v_eval_rows = np.arange(N - 24, N)
    codec_errs = {
        cname: {"qsa2048_max_abs": [], "qsa2048_rmse": [], "qsa2048_rel_l2": [],
                "full16k_max_abs": [], "full16k_rmse": [], "full16k_rel_l2": []}
        for cname in V_codecs
    }
    for pos in v_eval_rows:
        u = U0[pos]                # [12, 256]
        kv = K0[: pos + 1]
        L = u @ kv.T               # [12, pos+1]
        w_full = np.exp(L - L.max(axis=1, keepdims=True))
        p_full = w_full / w_full.sum(axis=1, keepdims=True)
        y_full_ref = p_full @ V0[: pos + 1]   # [12, 256]

        sel_ids = sel_all[pos][:2048]
        L_sel = L[:, sel_ids]
        w_sel = np.exp(L_sel - L_sel.max(axis=1, keepdims=True))
        p_sel = w_sel / w_sel.sum(axis=1, keepdims=True)
        y_sel_ref = p_sel @ V0[sel_ids]       # [12, 256]

        for cname, Vq in V_codecs.items():
            d_sel = (p_sel @ Vq[sel_ids]) - y_sel_ref
            codec_errs[cname]["qsa2048_max_abs"].append(float(np.max(np.abs(d_sel))))
            codec_errs[cname]["qsa2048_rmse"].append(float(np.sqrt(np.mean(d_sel ** 2))))
            codec_errs[cname]["qsa2048_rel_l2"].append(float(np.linalg.norm(d_sel) / (np.linalg.norm(y_sel_ref) + 1e-30)))
            d_full = (p_full @ Vq[: pos + 1]) - y_full_ref
            codec_errs[cname]["full16k_max_abs"].append(float(np.max(np.abs(d_full))))
            codec_errs[cname]["full16k_rmse"].append(float(np.sqrt(np.mean(d_full ** 2))))
            codec_errs[cname]["full16k_rel_l2"].append(float(np.linalg.norm(d_full) / (np.linalg.norm(y_full_ref) + 1e-30)))

    value_mean_centering = {
        "calibration_prefix_tokens": int(N // 2),
        "heldout_eval_tokens": int(N // 2),
        "eval_mean_energy_share_pct": round(100.0 * mu_eval_sq / (eval_sq_mean + 1e-30), 3),
        "calibration_shift_l2_ratio": round(math.sqrt(shift_sq / (mu_eval_sq + 1e-30)), 4),
        "calibration_strict_benefit": bool(shift_sq < mu_eval_sq),
        "v_rms_l2_ratio_vs_uncentered": {
            "static_cal_centered": round(math.sqrt(float(np.mean(np.sum(eval_cal_c ** 2, axis=1))) / (eval_sq_mean + 1e-30)), 4),
            "oracle_eval_centered": round(math.sqrt(float(np.mean(np.sum(eval_opt_c ** 2, axis=1))) / (eval_sq_mean + 1e-30)), 4),
            "block64_centered": round(math.sqrt(float(np.mean(np.sum(eval_blk_c ** 2, axis=1))) / (eval_sq_mean + 1e-30)), 4),
        },
        "per_token_linf_scale_p50_ratio_vs_uncentered": {
            "static_cal_centered": round(float(np.median(np.max(np.abs(eval_cal_c), axis=1) / v_linf_eval)), 4),
            "oracle_eval_centered": round(float(np.median(np.max(np.abs(eval_opt_c), axis=1) / v_linf_eval)), 4),
            "block64_centered": round(float(np.median(np.max(np.abs(eval_blk_c), axis=1) / v_linf_eval)), 4),
        },
        "S_V_shift_invariance_max_abs_diff": round(abs(S_V_cal_max - S_V_raw_max), 12),
        "attention_output_error_16k": {
            cname: {k: round(float(np.mean(v)), 6) for k, v in errs.items()}
            for cname, errs in codec_errs.items()
        },
    }

    return {
        "norms_and_value_spread_16k": {
            "Q_L2": pcts(q_l2),
            "u_scaled_L2": pcts(u_l2),
            "K_L2": pcts(k_l2),
            "V_L2": pcts(v_l2),
            "S_V_global_per_coord_range": pcts(S_V_coords),
            "D_V_per_64tok_block_max_dev": pcts(D_V_blks),
        },
        "band_energy_split": {
            "Q_owner0": main_band_e(Q0[::16].reshape(-1, 256)),
            "K_owner0": main_band_e(K0),
        },
        "svd_structure": {
            "K_global_post_rope": k_svd_global_post,
            "K_global_pre_rope": k_svd_global_pre,
            "V_global": v_svd_global,
            "K_per_64tok_block_mean": {
                "effective_rank_participation_ratio": round(float(np.mean(blk_k_pr)), 3),
                "cum_var_at_k": {str(k): round(float(np.mean(v)), 5) for k, v in blk_k_cum.items()},
            },
            "V_per_64tok_block_mean": {
                "effective_rank_participation_ratio": round(float(np.mean(blk_v_pr)), 3),
                "cum_var_at_k": {str(k): round(float(np.mean(v)), 5) for k, v in blk_v_cum.items()},
            },
        },
        "consecutive_cosine_similarity_16k": {
            "K_post_rope": cosine_lag_stats(K0, [1, 2, 4, 8, 16, 64]),
            "K_pre_rope": cosine_lag_stats(K0_pre, [1, 2, 4, 8, 16, 64]),
            "V": cosine_lag_stats(V0, [1, 2, 4, 8, 16, 64]),
        },
        "horizons": {
            "4k": eval_attention_horizon(4096, n_rows=24),
            "16k": eval_attention_horizon(16384, n_rows=24),
        },
        "value_mean_centering_16k": value_mean_centering,
    }


def profile_gdn_decay_spectrum(dump_dir):
    """Track 61 live probe: scan optional GDN StageDumper outputs for per-head decay lambda_h spectra."""
    if not os.path.isdir(dump_dir):
        return {"status": "unavailable", "layers": {}}
    gdn_layers = {}
    for entry in sorted(os.listdir(dump_dir)):
        if "GDN" not in entry.upper():
            continue
        stage_path = os.path.join(dump_dir, entry)
        if not os.path.isdir(stage_path):
            continue
        cand_path = None
        is_log_decay = False
        for sub in ("inputs", "outputs"):
            for fname, log_flag in (
                ("decay_f32.bin", False),
                ("lambda_f32.bin", False),
                ("g_f32.bin", True),
                ("log_decay_f32.bin", True),
            ):
                p = os.path.join(stage_path, sub, fname)
                if os.path.isfile(p):
                    cand_path = p
                    is_log_decay = log_flag
                    break
            if cand_path is not None:
                break
        if cand_path is None:
            continue
        arr = np.fromfile(cand_path, dtype=np.float32).astype(np.float64)
        hv = 48 if (arr.size >= 48 and arr.size % 48 == 0) else (32 if (arr.size >= 32 and arr.size % 32 == 0) else 0)
        if hv == 0:
            continue
        mat = arr.reshape(-1, hv)
        lam = np.exp(np.clip(mat, -40.0, 0.0)) if is_log_decay else np.clip(mat, 0.0, 1.0 - 1e-7)
        head_p50 = np.median(lam, axis=0)
        head_p90 = np.percentile(lam, 90, axis=0)
        amp_p90 = 1.0 / np.maximum(1.0 - head_p90, 1e-6)
        fast_90 = int(np.sum(head_p90 <= 0.90))
        mid_99 = int(np.sum((head_p90 > 0.90) & (head_p90 <= 0.99)))
        slow_99 = int(np.sum(head_p90 > 0.99))
        gdn_layers[entry] = {
            "n_tokens": int(mat.shape[0]),
            "n_value_heads": hv,
            "source_file": os.path.relpath(cand_path, dump_dir),
            "head_lambda_p50": pcts(head_p50),
            "head_lambda_p90": pcts(head_p90),
            "amplification_1_over_1_minus_lambda_p90": pcts(amp_p90),
            "head_buckets_by_p90": {
                "fast_le_0_90": fast_90,
                "mid_0_90_to_0_99": mid_99,
                "slow_gt_0_99_fp32_mandatory": slow_99,
            },
            "compressible_head_fraction_le_0_90": round(fast_90 / float(hv), 4),
        }
    return {
        "status": "captured" if gdn_layers else "not_present_in_dump",
        "layers": gdn_layers,
    }


def main():
    dump_dir = sys.argv[1]
    out_json = sys.argv[2]
    # Infer N_total from layer 3 replay
    d3_idx = os.path.join(dump_dir, "stage_0000_QWEN4EXP_QSA_INDEXER_layer3_qsa_indexer_rank0")
    _, N_total, _ = np.fromfile(f"{d3_idx}/inputs/replay_int32.bin", np.int32)[:3]
    N_total = int(N_total)

    profile = {
        "schema_version": "1.2.0",
        "model": {
            "name": "Qwen3.8-Flash-Next-UD-Q4_K_XL",
            "architecture": "qwen4exp",
            "n_layers": 48,
            "qsa_layers": [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47],
            "audited_layers": [3, 23, 43],
            "main_attention": {"q_heads": 24, "kv_heads": 2, "gqa_ratio": 12, "head_dim": 256, "rope_dim": 64, "nope_dim": 192, "rope_freq_base": 10000000.0, "scale": 0.0625},
            "indexer": {"q_heads": 4, "k_heads": 1, "head_dim": 128, "rope_dim": 64, "nope_dim": 64, "rope_freq_base": 10000000.0, "pool_size": 4, "top_k_pools": 512, "scale": QSA_SCALE},
            "prompt_type": "disjoint_real_code_and_technical_prose",
            "dumped_tokens": N_total,
        },
        "layers": {},
    }

    for layer, stage_num in [(3, 0), (23, 1), (43, 2)]:
        d_idx = os.path.join(dump_dir, f"stage_{stage_num:04d}_QWEN4EXP_QSA_INDEXER_layer{layer}_qsa_indexer_rank0")
        d_att = os.path.join(dump_dir, f"stage_{stage_num:04d}_QWEN4EXP_QSA_ATTENTION_layer{layer}_attention_rank0")
        d_kv = os.path.join(dump_dir, f"stage_{stage_num:04d}_KV_CACHE_APPEND_layer{layer}_kv_append_rank0")
        print(f"Profiling L{layer} (N={N_total})...", flush=True)
        profile["layers"][f"L{layer}"] = {
            "indexer": profile_indexer(layer, d_idx, N_total),
            "main_attention": profile_main_attention(layer, d_att, d_kv, d_idx, N_total),
        }

    profile["gdn_decay_and_head_spectrum"] = profile_gdn_decay_spectrum(dump_dir)

    with open(out_json, "w") as f:
        json.dump(profile, f, indent=2)
    print(f"Wrote {out_json} ({os.path.getsize(out_json):,} bytes)")

    # Print concise high-signal summary to stdout for instant inspection
    for lk in ("L3", "L23", "L43"):
        ix = profile["layers"][lk]["indexer"]
        ma = profile["layers"][lk]["main_attention"]
        print(f"\n==================== {lk} SUMMARY ====================")
        print("INDEXER norms(p50): ||q||_2=", ix["norms_and_magnitudes_16k"]["q_L2"]["p50"],
              "||k||_2=", ix["norms_and_magnitudes_16k"]["k_L2"]["p50"],
              "||k||_1=", ix["norms_and_magnitudes_16k"]["k_L1"]["p50"],
              "crest=", ix["norms_and_magnitudes_16k"]["k_crest_factor"]["p50"])
        print("INDEXER SVD PR eff_rank: K_post=", ix["svd_and_band_structure"]["pooled_keys_post_rope"]["effective_rank_participation_ratio"],
              "K_pre=", ix["svd_and_band_structure"]["pooled_keys_pre_rope"]["effective_rank_participation_ratio"],
              "Q_post=", ix["svd_and_band_structure"]["prepared_query_h0_post_rope"]["effective_rank_participation_ratio"],
              "Q_pre=", ix["svd_and_band_structure"]["prepared_query_h0_pre_rope"]["effective_rank_participation_ratio"])
        print("INDEXER cos(k_i,k_{i+1}): post=", ix["consecutive_cosine_similarity"]["pooled_keys_post_rope"]["1"]["p50"],
              "pre=", ix["consecutive_cosine_similarity"]["pooled_keys_pre_rope"]["1"]["p50"],
              "nope64=", ix["consecutive_cosine_similarity"]["pooled_keys_nope64_only"]["1"]["p50"])
        b16_post = ix["box_geometry_16k_chronological_post_rope"]["16"]
        b16_pre = ix["box_geometry_16k_chronological_pre_rope"]["16"]
        b16_km = ix["box_geometry_16k_subspace_and_clustered_W16"]["W16_kmeans_post_rope_128d"]
        b16_np = ix["box_geometry_16k_subspace_and_clustered_W16"]["W16_chrono_nope64_only"]
        b16_kmnp = ix["box_geometry_16k_subspace_and_clustered_W16"]["W16_kmeans_nope64_only"]
        print(f"INDEXER W16 box_cap p50/t512: chrono_post={b16_post['ratio_p50_cap_to_t512']}x (pruned={b16_post['pruned_frac_below_t512']}) | "
              f"chrono_pre={b16_pre['ratio_p50_cap_to_t512']}x (pruned={b16_pre['pruned_frac_below_t512']}) | "
              f"kmeans_post={b16_km['ratio_p50_cap_to_t512']}x (pruned={b16_km['pruned_frac_below_t512']}) | "
              f"chrono_nope64={b16_np['ratio_p50_cap_to_t512']}x (pruned={b16_np['pruned_frac_below_t512']}) | "
              f"kmeans_nope64={b16_kmnp['ratio_p50_cap_to_t512']}x (pruned={b16_kmnp['pruned_frac_below_t512']})")
        print("INDEXER W16 |q|.r band share (post):", b16_post["box_radius_dot_share_by_band"])
        print("INDEXER Phase2A exact screen 16K: INT8=", ix["per_pool_int8_int4_exact_screening_16k"]["int8_exact_screen"],
              "INT4=", ix["per_pool_int8_int4_exact_screening_16k"]["int4_exact_screen"])
        print("INDEXER Top-512 Jaccard d=1,4,16:",
              ix["adjacent_query_top512_overlap_16k"]["pairwise_by_lag"]["1"]["overlap_frac_mean"],
              ix["adjacent_query_top512_overlap_16k"]["pairwise_by_lag"]["4"]["overlap_frac_mean"],
              ix["adjacent_query_top512_overlap_16k"]["pairwise_by_lag"]["16"]["overlap_frac_mean"],
              "union M=8,16,32:", ix["adjacent_query_top512_overlap_16k"]["contiguous_window_union"])
        cra = ix["cross_row_ambiguity_union_16k"]
        print("INDEXER Cross-Row Ambiguity Union Bq=16/32 (u%):",
              "FP32xK8=", cra["fp32_q_int8_k_per_head"]["by_tile_size"]["Bq=16"]["union_ambig_u_pct"],
              "/", cra["fp32_q_int8_k_per_head"]["by_tile_size"]["Bq=32"]["union_ambig_u_pct"],
              "| Q8xK8=", cra["q8_q_int8_k_per_head"]["by_tile_size"]["Bq=16"]["union_ambig_u_pct"],
              "/", cra["q8_q_int8_k_per_head"]["by_tile_size"]["Bq=32"]["union_ambig_u_pct"],
              "| Q8xK8+Joint16=", cra["q8_q_int8_k_joint16_relu"]["by_tile_size"]["Bq=16"]["union_ambig_u_pct"],
              "/", cra["q8_q_int8_k_joint16_relu"]["by_tile_size"]["Bq=32"]["union_ambig_u_pct"])
        drp = ix["dynamic_refine_and_head_exit_16k"]
        print("INDEXER Dynamic Refine + 4-Head Exit:",
              "box/exact_RMS=", drp["box_diag_to_exact_residual_l2_rms_ratio"],
              "dot_cut=", drp["head_dot_reduction_pct"], "%",
              "suffix_skip=", drp["suffix_pools_skipped_mean"],
              "head_exits=", drp["partial_head_early_exits_mean"],
              "mismatches=", drp["parity_mismatches"])
        h16 = ma["horizons"]["16k"]
        vmc = ma["value_mean_centering_16k"]
        print("MAIN V-Mean Centering: mean_energy_share=", vmc["eval_mean_energy_share_pct"], "%",
              "cal_shift_ratio=", vmc["calibration_shift_l2_ratio"],
              "rms_ratio(cal/blk64)=", vmc["v_rms_l2_ratio_vs_uncentered"]["static_cal_centered"],
              "/", vmc["v_rms_l2_ratio_vs_uncentered"]["block64_centered"],
              "H64-INT4 QSA2048 relL2(raw/cal/blk64)=",
              vmc["attention_output_error_16k"]["h64_int4_uncentered"]["qsa2048_rel_l2"],
              "/", vmc["attention_output_error_16k"]["h64_int4_static_cal_centered"]["qsa2048_rel_l2"],
              "/", vmc["attention_output_error_16k"]["h64_int4_block64_centered"]["qsa2048_rel_l2"])
        print("MAIN SVD PR eff_rank: K_post=", ma["svd_structure"]["K_global_post_rope"]["effective_rank_participation_ratio"],
              "K_pre=", ma["svd_structure"]["K_global_pre_rope"]["effective_rank_participation_ratio"],
              "V=", ma["svd_structure"]["V_global"]["effective_rank_participation_ratio"],
              "S_V_max=", ma["norms_and_value_spread_16k"]["S_V_global_per_coord_range"]["max"])
        print("MAIN 16K logit gap p50/p90/max:", h16["logit_gap_max_minus_s"]["p50"], h16["logit_gap_max_minus_s"]["p90"], h16["logit_gap_max_minus_s"]["max"],
              "pct>th:", h16["logit_gap_max_minus_s"]["pct_keys_gap_gt"])
        print("MAIN 16K softmax: alpha(tok0) p50=", h16["softmax_concentration"]["alpha_tok0"]["p50"],
              "exp(H) p50=", h16["softmax_concentration"]["effective_support_exp_H"]["p50"],
              "top16_mass p50=", h16["softmax_concentration"]["cum_mass_in_top_k"]["16"]["p50"],
              "top64_mass p50=", h16["softmax_concentration"]["cum_mass_in_top_k"]["64"]["p50"],
              "QSA2048_mass p50=", h16["softmax_concentration"]["qsa_selected_2048_mass_captured"]["p50"])
        print("MAIN 16K GQA 12-head: logit_corr p50=", h16["gqa_12head_cross_head"]["pairwise_logit_pearson_corr"]["p50"],
              "top16_jacc p50=", h16["gqa_12head_cross_head"]["pairwise_top16_jaccard"]["p50"],
              "union/12K=", h16["gqa_12head_cross_head"]["union_over_12K_ratio"])


if __name__ == "__main__":
    main()
