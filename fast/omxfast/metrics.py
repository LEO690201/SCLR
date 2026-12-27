"""Official TAPVid-3D metrics for OmniX trajectory predictions."""

from __future__ import annotations

import numpy as np


def world_to_target_camera(tracks_world: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    """Express world-space tracks in each target frame's *camera* frame.

    TAPVid-3D stores ``tracks_XYZ[t]`` in the camera frame of frame ``t``
    (verified: projecting ``tracks_XYZ[qf]`` with the rescaled K reproduces
    ``queries_xyt`` to ~1e-5 px).  OmniX predicts a **world**-space trajectory
    field, so the two must be brought into the same frame before scoring.

    Args:
        tracks_world: ``[T, N, 3]``
        c2w: ``[T, 3, 4]`` camera-to-world of the target frames
    Returns:
        ``[T, N, 3]`` camera-frame tracks.
    """
    R = np.asarray(c2w, dtype=np.float64)[:, :3, :3]
    t = np.asarray(c2w, dtype=np.float64)[:, :3, 3]
    Rt = np.transpose(R, (0, 2, 1))
    return np.einsum("tij,tnj->tni", Rt, np.asarray(tracks_world, dtype=np.float64) - t[:, None, :])


def project_camera_points(pts_cam: np.ndarray, K) -> np.ndarray:
    """Pinhole projection of camera-frame points ``[T, N, 3]`` -> ``[T, N, 2]``."""
    z = np.maximum(pts_cam[..., 2], 1e-12)
    u = K[0] * pts_cam[..., 0] / z + K[2]
    v = K[1] * pts_cam[..., 1] / z + K[3]
    return np.stack([u, v], axis=-1)


def query_reprojection_error(clip) -> float:
    """Sanity check on the GT frame convention and the rescaled intrinsics.

    Projects ``gt_tracks`` at each query's own frame with the **280x504**
    intrinsics and compares with ``query_xy``.  A value ~1e-5 px certifies both
    that ``tracks_XYZ`` is camera-frame and that the crop rescaling is right.
    """
    pts_cam = np.asarray(clip.gt_tracks, dtype=np.float64)[clip.query_t, np.arange(len(clip.query_t))]
    uv = project_camera_points(pts_cam[None], clip.intrinsics)[0]
    return float(np.nanmedian(np.linalg.norm(uv - clip.query_xy, axis=-1)))


def median_scale(pred: np.ndarray, gt: np.ndarray, query_t: np.ndarray) -> float:
    """Global median scale alignment on the query frames (TAPVid-3D 'median')."""
    pn = np.linalg.norm(pred, axis=-1)
    gn = np.linalg.norm(gt, axis=-1)
    vp = [max(pn[int(qf), qi], 1e-12) for qi, qf in enumerate(query_t)]
    vg = [max(gn[int(qf), qi], 1e-12) for qi, qf in enumerate(query_t)]
    return float(np.median(vg) / max(np.median(vp), 1e-12))


def apd_metrics(pred: np.ndarray, gt: np.ndarray, visible: np.ndarray, K, query_t) -> dict:
    """Depth-adaptive APD@{1,2,4,8,16}px plus world-space EPE, after median scaling."""
    import math

    s = median_scale(pred, gt, query_t)
    ps = pred * s
    vis = visible.astype(bool)
    d = np.linalg.norm(ps - gt, axis=-1)
    epe = float(d[vis].mean()) if vis.any() else float("nan")
    f = math.sqrt(float(K[0]) * float(K[1]))
    z = gt[..., 2]
    nv = int(vis.sum())
    out = {"epe": epe, "scale": s, "n_visible": nv}
    for pix in (1, 2, 4, 8, 16):
        w = (d < z * (pix / max(f, 1e-8))) & vis
        out[f"apd{pix}"] = float(w.sum() / max(nv, 1))
    return out


def tapvid3d_metrics(
    pred_tracks: np.ndarray,  # [T, N, 3]
    gt_tracks: np.ndarray,  # [T, N, 3]
    gt_visible: np.ndarray,  # [T, N]
    intrinsics: np.ndarray,  # [4]
    pred_occluded: np.ndarray | None = None,
    scaling: str = "median",
    query_points: np.ndarray | None = None,
) -> dict:
    """Call the *vendored official* implementation from the OmniX repo."""
    from src.eval.trajectory_metric import compute_tapvid3d_metrics

    T, N = gt_visible.shape
    if pred_occluded is None:
        pred_occluded = np.zeros_like(gt_visible, dtype=bool)
    gt_occ = ~gt_visible.astype(bool)
    m = compute_tapvid3d_metrics(
        gt_occ,
        gt_tracks.astype(np.float64),
        pred_occluded.astype(bool),
        pred_tracks.astype(np.float64),
        np.asarray(intrinsics, dtype=np.float64),
        scaling=scaling,
        query_points=query_points,
        order="t n",
    )
    out = {}
    for k, v in m.items():
        arr = np.asarray(v, dtype=np.float64)
        out[k] = float(arr.reshape(-1)[0]) if arr.size == 1 else arr
    return out


def summarize_tapvid3d(per_clip: list[dict]) -> dict:
    """Mean of per-clip metrics (the official aggregation across videos)."""
    keys = [
        "average_jaccard",
        "average_pts_within_thresh",
        "occlusion_accuracy",
        "pts_within_1",
        "pts_within_2",
        "pts_within_4",
        "pts_within_8",
        "pts_within_16",
        "jaccard_1",
        "jaccard_2",
        "jaccard_4",
        "jaccard_8",
        "jaccard_16",
    ]
    out = {}
    for k in keys:
        vals = [float(c[k]) for c in per_clip if k in c and np.isfinite(float(c[k]))]
        if vals:
            out[k] = float(np.mean(vals))
    out["n_clips"] = len(per_clip)
    return out
