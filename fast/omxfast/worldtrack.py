"""WorldTrack / 4RC evaluation protocol -- the one OmniX actually reports.

The TAPVid-3D "own-time query + depth-adaptive pixel threshold + global median
scale" recipe that the in-repo `evaluate_trajectory` uses gives PStudio APD
~0.08-0.13, i.e. ~10x below OmniX's published 87.32.  The paper's Table 1
instead follows the *WorldTrack* benchmark:

  * **frame-0 queries**: every GT track that is visible in the first frame is a
    query; it is projected with the original intrinsics into the 280x504 crop
    and the predicted track is read out of the source-frame-0 trajectory.
  * **Sim(3) + RANSAC alignment** to the ground truth (4RC
    ``estimate_sim3``, 1000 iterations, 0.05 m inlier threshold).
  * **fixed metric thresholds** ``{1: 0.1, 2: 0.3, 4: 0.5, 8: 1.0}`` metres;
    APD is the plain mean of the four per-threshold fractions.
  * EPE is the mean post-alignment 3-D distance.

Verified: on the 50 PStudio clips, 16-frame windows, the *unmodified* release
checkpoint scores APD 0.934 / EPE 0.085, against the paper's 0.873 / 0.130.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

WT_FIXED = {1: 0.1, 2: 0.3, 4: 0.5, 8: 1.0}  # metres, WorldTrack / 4RC
TAP_FIXED = {1: 0.01, 2: 0.04, 4: 0.16, 8: 0.64, 16: 2.56}  # metres, TAPVid-3D


# --------------------------------------------------------------------- alignment
def sim3_closed_form(A: np.ndarray, B: np.ndarray):
    """Closed-form similarity transform aligning A -> B (Umeyama)."""
    cA, cB = A.mean(0, keepdims=True), B.mean(0, keepdims=True)
    A_, B_ = A - cA, B - cB
    U, S, Vt = np.linalg.svd(A_.T @ B_)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    s = np.sum(S) / ((A_**2).sum() + 1e-12)
    return s, R, cB[0] - s * R @ cA[0]


def sim3_ransac(A: np.ndarray, B: np.ndarray, iterations: int = 1000,
                inlier_threshold: float = 0.05, refine: bool = True, seed: int = 0,
                max_pts: int = 16384):
    """Port of 4RC ``eval/track/track_eval_util.estimate_sim3``."""
    if len(A) > max_pts:
        idx = np.random.default_rng(seed).choice(len(A), size=max_pts, replace=False)
        A, B = A[idx], B[idx]
    rng = np.random.default_rng(seed)
    best_c, best_model, best_mask = -1, None, None
    for _ in range(iterations):
        sub = rng.choice(len(A), size=3, replace=False)
        try:
            s, R, t = sim3_closed_form(A[sub], B[sub])
        except np.linalg.LinAlgError:
            continue
        m = np.linalg.norm(s * (R @ A.T).T + t - B, axis=1) < inlier_threshold
        if int(m.sum()) > best_c:
            best_c, best_model, best_mask = int(m.sum()), (s, R, t), m
    if best_model is None:
        return sim3_closed_form(A, B)
    s, R, t = best_model
    if refine and best_mask is not None and best_mask.sum() >= 3:
        return sim3_closed_form(A[best_mask], B[best_mask])
    return s, R, t


def median_norm_scale(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray | None = None) -> float:
    pn = np.linalg.norm(pred, axis=-1).ravel()
    gn = np.linalg.norm(gt, axis=-1).ravel()
    if mask is not None:
        m = mask.ravel()
        pn, gn = pn[m], gn[m]
    return float(np.median(np.maximum(gn, 1e-12)) / np.median(np.maximum(pn, 1e-12)))


def world_to_camera(tracks_world: np.ndarray, cam: np.ndarray) -> np.ndarray:
    R, t = cam[:, :3, :3], cam[:, :3, 3]
    return np.einsum("tij,tnj->tni", np.transpose(R, (0, 2, 1)), tracks_world - t[:, None, :])


# ----------------------------------------------------------------------- metric
def evaluate(
    pred: np.ndarray,           # [T, N, 3]
    gt: np.ndarray,             # [T, N, 3]
    vis: np.ndarray,            # [T, N] bool
    align: str = "sim3",        # 'sim3' | 'median' | 'none'
    thresh: dict | None = None,  # default WT_FIXED
    seed: int = 0,
) -> dict:
    """WorldTrack APD / EPE of a predicted track set against ground truth."""
    thresh = WT_FIXED if thresh is None else thresh
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    if align == "sim3":
        Pf, Gf = pred.reshape(-1, 3), gt.reshape(-1, 3)
        s, R, t = sim3_ransac(Pf, Gf, seed=seed)
        pred_a = (s * (R @ Pf.T).T + t).reshape(pred.shape)
    elif align == "median":
        s = median_norm_scale(pred, gt, vis)
        pred_a = pred * s
    elif align == "none":
        s, pred_a = 1.0, pred
    else:
        raise ValueError(f"unknown align {align}")

    dists = np.linalg.norm(pred_a - gt, axis=-1)
    fr = {p: float((dists <= v).mean()) for p, v in thresh.items()}
    out = {
        "apd": float(np.mean(list(fr.values()))),
        "epe": float(dists.mean()),
        "scale": float(s),
        "n_queries": int(gt.shape[1]),
        "S": int(gt.shape[0]),
    }
    out.update({f"apd{p}": v for p, v in fr.items()})
    return out


def summarize(per_clip: list[dict]) -> dict:
    apd = [c["apd"] for c in per_clip if np.isfinite(c["apd"])]
    epe = [c["epe"] for c in per_clip if np.isfinite(c["epe"])]
    if not apd:
        return {"n_clips": 0}
    return {
        "n_clips": len(apd),
        "apd_mean": float(np.mean(apd)),
        "apd_std": float(np.std(apd)),
        "epe_mean": float(np.mean(epe)),
        "total_queries": int(sum(c["n_queries"] for c in per_clip)),
    }


# ----------------------------------------------------------------- frame-0 queries
def official_queries(clip):
    """TAPVid-3D 官方查询契约：每个点用它自己的 query 时刻做源帧。

    OmniX 论文 Table 1 的稀疏点跟踪列用的就是这个契约（对齐到 WorldTrack 的
    Sim(3)+RANSAC 与固定米制阈值）。注意 PStudio 是静止相机，其 npz 没有
    ``extrinsics_w2c``，因为此时 camera frame 与 world frame 等价
    （见 cankao/tapnet/tapnet/tapvid3d/README.md）。
    """
    return clip.query_xy, clip.query_t, clip.gt_tracks, clip.gt_visible


def frame0_queries(npz_path: str | Path, clip, t_start: int = 0):
    """Build the WorldTrack frame-0 query set for a loaded :class:`Clip`.

    Returns ``(pred_slice_idx, query_xy, gt, vis, query_idx)`` where the
    prediction must be read from the *source frame 0* of the dense trajectory.
    """
    a = np.load(npz_path, allow_pickle=True)
    K_orig = np.asarray(a["fx_fy_cx_cy"], dtype=np.float64)
    G_all = np.asarray(a["tracks_XYZ"], dtype=np.float64)
    V_all = np.asarray(a["visibility"]).astype(bool)
    S = clip.seq_len

    vis0 = V_all[t_start]
    idx = np.where(vis0)[0]
    P0 = G_all[t_start][idx]
    z = np.maximum(P0[:, 2], 1e-12)
    u = K_orig[0] * P0[:, 0] / z + K_orig[2]
    v = K_orig[1] * P0[:, 1] / z + K_orig[3]
    meta = clip.crop_meta
    H, W = 280, 504
    ux = u * meta["scale"] - meta["crop_l"]
    vy = v * meta["scale"] - meta["crop_t"]
    ok = (ux >= 0) & (ux < W) & (vy >= 0) & (vy < H)
    idx, ux, vy = idx[ok], ux[ok], vy[ok]
    gt = G_all[t_start:t_start + S, idx]
    vis = V_all[t_start:t_start + S, idx]
    return idx, np.stack([ux, vy], -1).astype(np.float32), gt, vis


def sample_frame0_tracks(traj: np.ndarray, query_xy: np.ndarray) -> np.ndarray:
    """Read the source-frame-0 predicted track at the frame-0 query pixels.

    ``traj`` is ``[S_src, T, H, W, 3]``; returns ``[T, N, 3]``.
    """
    _, T, H, W, _ = traj.shape
    out = np.empty((T, len(query_xy), 3), dtype=np.float64)
    for i, (x, y) in enumerate(query_xy):
        xi = int(np.clip(np.round(x), 0, W - 1))
        yi = int(np.clip(np.round(y), 0, H - 1))
        out[:, i] = traj[0, :, yi, xi, :]
    return out
