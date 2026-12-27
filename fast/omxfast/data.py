"""TAPVid-3D clip loading for OmniX.

The release checkpoint expects 280x504 inputs obtained by "cover-resize +
center-crop" of the original frames, and an ``image_info`` tensor of shape
``[B, S, 4]`` whose columns are ``(frame_idx, video_idx, local_time_idx,
global_time_idx)``.  This module reproduces exactly the protocol used by
``cankao/OmniX/batch_eval.py`` so that our numbers are directly comparable with
the published ones.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import PIL.Image
import torch

import os as _os_TGT
_SC_TGT = float(_os_TGT.environ.get("OMNIX_INPUT_SCALE", "1.0") or 1.0)
TARGET_W, TARGET_H = int(round(504*_SC_TGT/14))*14, int(round(280*_SC_TGT/14))*14

DATASETS = {
    # name -> (directory, nominal fps stride handling)
    "drivetrack": "drivetrack",
    "pstudio": "pstudio",
    "adt": "adt_sealed12_v1/sealed_annotations",
    "adt_hf": "adt_hf/adt",
}


def _decode(jb: bytes) -> PIL.Image.Image:
    return PIL.Image.open(io.BytesIO(bytes(jb))).convert("RGB")


def cover_center_crop(img: PIL.Image.Image, tw: int = TARGET_W, th: int = TARGET_H):
    """Cover-resize then center-crop; returns (image, meta) with a 2D remap."""
    iw, ih = img.size
    s = max(tw / iw, th / ih) + 1e-8
    rw, rh = int(iw * s), int(ih * s)
    resample = PIL.Image.Resampling.BICUBIC if s > 1 else PIL.Image.Resampling.LANCZOS
    img = img.resize((rw, rh), resample)
    left, top = (rw - tw) / 2.0, (rh - th) / 2.0
    return img.crop((left, top, left + tw, top + th)), {"scale": s, "crop_l": left, "crop_t": top}


def map_xy(xy, meta):
    return float(xy[0]) * meta["scale"] - meta["crop_l"], float(xy[1]) * meta["scale"] - meta["crop_t"]


@dataclass
class Clip:
    """One evaluation clip, ready to be fed to the model."""

    name: str
    dataset: str
    batch: dict
    gt_tracks: np.ndarray  # [S, N, 3] **camera-frame** GT (z == depth)
    gt_visible: np.ndarray  # [S, N] bool
    query_xy: np.ndarray  # [N, 2] in the 280x504 frame
    query_t: np.ndarray  # [N] int, local frame index
    intrinsics: np.ndarray  # [4] fx, fy, cx, cy **in the 280x504 frame**
    n_frames_raw: int
    t_start: int
    crop_meta: dict | None = None

    @property
    def seq_len(self) -> int:
        return int(self.batch["image"].shape[1])

    @property
    def n_queries(self) -> int:
        return int(self.query_xy.shape[0])


def load_clip(
    npz_path: str | Path,
    dataset: str = "drivetrack",
    t_start: int = 0,
    seq_len: int = 16,
    device: str | torch.device = "cuda",
    max_queries: Optional[int] = None,
) -> Optional[Clip]:
    """Load one ``.npz`` clip and cut ``seq_len`` frames starting at ``t_start``.

    Returns ``None`` when the clip has no usable query points in the window.
    """
    npz_path = Path(npz_path)
    a = np.load(npz_path, allow_pickle=True)
    if "images_jpeg_bytes" in a.files:
        img_bytes = a["images_jpeg_bytes"]
    else:
        raise KeyError(f"{npz_path} has no images_jpeg_bytes (keys={a.files})")

    qs = np.asarray(a["queries_xyt"])
    gt_tracks_all = np.asarray(a["tracks_XYZ"])
    gt_vis_all = np.asarray(a["visibility"])
    K = np.asarray(a["fx_fy_cx_cy"], dtype=np.float64)
    total = len(img_bytes)

    t_end = min(t_start + seq_len, total)
    if t_end - t_start < 2:
        return None

    meta = None
    frames = []
    for i in range(t_start, t_end):
        img, meta = cover_center_crop(_decode(img_bytes[i]))
        frames.append(np.asarray(img))
    real_len = len(frames)
    while len(frames) < seq_len:  # pad short clips by repeating the last frame
        frames.append(frames[-1].copy())

    images = torch.from_numpy(np.stack(frames) / 255.0).permute(0, 3, 1, 2).float()

    # ---- select queries that exist inside the window and survive the crop ----
    sel, qxy, qt = [], [], []
    for qi, q in enumerate(qs):
        x, y, t = float(q[0]), float(q[1]), int(round(float(q[2])))
        if not (t_start <= t < t_end):
            continue
        cx, cy = map_xy((x, y), meta)
        if 0 <= cx < TARGET_W and 0 <= cy < TARGET_H:
            sel.append(qi)
            qxy.append((cx, cy))
            qt.append(t - t_start)

    if not sel:
        return None
    # r262: 查询子集稳健性检验 —— 按 (frac, seed) 随机保留一部分查询
    _qs_env = __import__("os").environ.get("OMNIX_QUERY_SUBSET", "")
    if _qs_env:
        try:
            _fr, _sd = (v.strip() for v in _qs_env.split(","))
            _fr = float(_fr); _sd = int(_sd)
            _rng = __import__("numpy").random.default_rng(_sd)
            _n = max(4, int(round(len(sel) * _fr)))
            _keep = np.sort(_rng.choice(len(sel), size=min(_n, len(sel)), replace=False))
            sel = [sel[i] for i in _keep]
            qxy = [qxy[i] for i in _keep]
            qt = [qt[i] for i in _keep]
        except Exception as _e:
            print("[query-subset] 解析失败:", _e, flush=True)
    if max_queries is not None and len(sel) > max_queries:
        keep = np.linspace(0, len(sel) - 1, max_queries).round().astype(int)
        sel = [sel[i] for i in keep]
        qxy = [qxy[i] for i in keep]
        qt = [qt[i] for i in keep]

    sel_arr = np.asarray(sel, dtype=np.int64)
    qxy = np.asarray(qxy, dtype=np.float32)
    qt = np.asarray(qt, dtype=np.int64)

    gtt = gt_tracks_all[t_start:t_end, sel_arr, :]
    gtv = gt_vis_all[t_start:t_end, sel_arr]
    if gtt.shape[0] < seq_len:
        pad = seq_len - gtt.shape[0]
        gtt = np.concatenate([gtt, np.zeros((pad, gtt.shape[1], 3), dtype=gtt.dtype)])
        gtv = np.concatenate([gtv, np.zeros((pad, gtv.shape[1]), dtype=gtv.dtype)])

    ii = torch.from_numpy(
        np.stack(
            [np.arange(seq_len), np.zeros(seq_len, dtype=np.int64), np.arange(seq_len), np.arange(seq_len)],
            axis=1,
        )
    )
    dev = torch.device(device)
    batch = {"image": images.unsqueeze(0).to(dev), "image_info": ii.unsqueeze(0).to(dev)}

    # Intrinsics must follow the 504x280 crop: the official -- but buggy --
    # batch_eval.py forgets this step, which inflates every depth-adaptive
    # threshold by 1/s and makes the numbers optimistic.  We rescale.
    K_scaled = np.array(
        [
            K[0] * meta["scale"],
            K[1] * meta["scale"],
            K[2] * meta["scale"] - meta["crop_l"],
            K[3] * meta["scale"] - meta["crop_t"],
        ],
        dtype=np.float64,
    )

    # r195: 半分辨率探针(放在 K_scaled 之后, 几何自洽)
    _dn = float(__import__("os").environ.get("OMNIX_INPUT_DOWN", "1") or 1)
    if _dn > 1.0001:
        _im = images.to(dev)                      # [S,3,H,W]
        _H2 = int(round(_im.shape[-2] / _dn))
        _W2 = int(round(_im.shape[-1] / _dn))
        _im2 = torch.nn.functional.interpolate(_im, size=(_H2, _W2),
                                              mode="bilinear", align_corners=False
                                              ).unsqueeze(0)              # [1,S,3,H2,W2]
        batch = {"image": _im2, "image_info": ii.unsqueeze(0).to(dev)}
        qxy = qxy / _dn
        K_scaled = np.array([K_scaled[0] / _dn, K_scaled[1] / _dn,
                             K_scaled[2] / _dn, K_scaled[3] / _dn], dtype=np.float64)
    return Clip(
        name=npz_path.name,
        dataset=dataset,
        batch=batch,
        gt_tracks=gtt,
        gt_visible=gtv,
        query_xy=qxy,
        query_t=qt,
        intrinsics=K_scaled,
        n_frames_raw=total,
        t_start=t_start,
        crop_meta=meta,
    )


def list_clips(root: str | Path, dataset: str = "drivetrack"):
    d = Path(root) / DATASETS.get(dataset, dataset)
    return sorted(d.glob("*.npz"))


_SPARSE_MAP = {}   # r1262: 稀疏轨迹的像素->列号映射（由 bench 在采样前填充）


def sample_tracks(traj: np.ndarray, query_xy: np.ndarray, query_t: np.ndarray) -> np.ndarray:
    """Pick the predicted 3D track at each query pixel.

    ``traj`` has shape ``[S_src, T, H, W, 3]`` where axis 0 is the *source*
    (query) frame and axis 1 is the *target* time.  Returns ``[T, N, 3]``.
    """
    S, T, H, W, _ = traj.shape
    out = np.empty((T, len(query_t), 3), dtype=np.float32)
    if H == 1 and W != 1 and _SPARSE_MAP.get("map") is not None:
        # r1262: 稀疏轨迹契约 —— traj 形状 [S_src, T, 1, Nq, 3]，
        # 第 3 轴是"被选中的像素列"，其顺序由 trajectory._QBUF["idx"] 给出。
        smap = _SPARSE_MAP["map"]
        src_w = int(_SPARSE_MAP["W"])
        for qi, qf in enumerate(query_t):
            x = int(np.clip(np.round(query_xy[qi, 0]), 0, src_w - 1))
            y = int(np.round(query_xy[qi, 1]))
            col = smap.get(y * src_w + x)
            if col is None:
                out[:, qi, :] = 0.0
            else:
                out[:, qi, :] = traj[int(qf), :, 0, col, :]
        return out
    for qi, qf in enumerate(query_t):
        x = int(np.clip(np.round(query_xy[qi, 0]), 0, W - 1))
        y = int(np.clip(np.round(query_xy[qi, 1]), 0, H - 1))
        out[:, qi, :] = traj[int(qf), :, y, x, :]
    return out
