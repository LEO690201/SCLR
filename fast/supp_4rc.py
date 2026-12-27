"""补充实验（跨模型）：把"时间锚点 + 重建（线性 vs SE(3)）"的配方搬到 4RC 上。

流程：
  1) 以 4RC 官方时间预算（≤30 帧）跑一次  => 参考轨迹
  2) 以 M 个均匀锚点跑一次                => 锚点轨迹
  3) 两种重建把锚点轨迹扩到全部时刻：(a) 线性  (b) SE(3) 恒定体速度
  4) 与参考比较 3D 误差（全部像素 + 分位数）并记录延迟
"""
import os, sys, glob, time, json, argparse
import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("FOURC_ROOT", os.path.join(_REPO_ROOT, "external", "4RC"))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from arc.models.arc import Arc
from arc.dust3r.inference_multiview import inference
from arc.dust3r.utils.image import load_images


def run_4rc(model, paths, query_idx, device):
    imgs = load_images(paths, size=512, verbose=False, patch_size=14)
    try:
        run_4rc.last_imgs = [np.asarray(im['img'][0].permute(1, 2, 0).cpu().numpy(), np.uint8) if hasattr(im['img'], 'permute') else np.asarray(im['img'], np.uint8) for im in imgs]
    except Exception:
        run_4rc.last_imgs = None
    q = [int(query_idx)] * len(imgs)
    for im in imgs:
        im["track_query_idx"] = torch.tensor(q)
    t0 = time.time()
    with torch.no_grad():
        out, prof = inference(imgs, model, device, dtype="bf16-mixed",
                              verbose=False, profiling=True, use_center_as_anchor=False)
    dt = time.time() - t0
    preds = out["preds"]
    # track: 每个 view 上、query 帧像素的轨迹 [H,W,3]
    tracks = []
    cam_intr, cam_extr = [], []
    for i, p in enumerate(preds):
        tk = p.get("track", None)
        if tk is None:
            raise RuntimeError("no track key, keys=%s" % list(p.keys()))
        tk = tk.detach().float().cpu().numpy()
        if tk.ndim == 4:
            tk = tk[0]
        tracks.append(tk)
        ci = p.get("intrinsic", None); ce = p.get("extrinsic", None)
        if ci is not None: cam_intr.append(ci.detach().float().cpu().numpy())
        if ce is not None: cam_extr.append(ce.detach().float().cpu().numpy())
    run_4rc.last_cam = dict(intr=np.stack(cam_intr, 0) if cam_intr else None,
                            extr=np.stack(cam_extr, 0) if cam_extr else None)
    return np.stack(tracks, 0), dt, prof.get("total_time", float("nan")), list(preds[0].keys())


def kabsch_rigid(P, Q, w=None, iters=3, thresh=None):
    """估计 (R,t) 使 R P + t ≈ Q（列向量约定），带简单鲁棒重加权。"""
    P = np.asarray(P, dtype=np.float64); Q = np.asarray(Q, dtype=np.float64)
    if w is None:
        w = np.ones(len(P))
    R = np.eye(3); t = np.zeros(3)
    for _ in range(iters):
        W = w[:, None]
        mu_p = (W * P).sum(0) / W.sum(); mu_q = (W * Q).sum(0) / W.sum()
        H = (W * (P - mu_p)).T @ (Q - mu_q)
        U, S, Vt = np.linalg.svd(H)
        d = np.sign(np.linalg.det(Vt.T @ U.T))
        D = np.diag([1, 1, d])
        R = Vt.T @ D @ U.T
        t = mu_q - R @ mu_p
        if thresh is not None:
            r = np.linalg.norm((P @ R.T + t) - Q, axis=1)
            w = np.clip(thresh / np.maximum(r, 1e-9), 0, 1) * (r < 5 * thresh)
            w = np.maximum(w, 1e-6)
    return R, t


def so3_log(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1); th = np.arccos(c)
    if th < 1e-9: return np.zeros(3)
    v = np.array([R[2, 1]-R[1, 2], R[0, 2]-R[2, 0], R[1, 0]-R[0, 1]]) * (th / (2*np.sin(th)))
    return v


def so3_exp(w):
    th = np.linalg.norm(w)
    if th < 1e-9: return np.eye(3)
    k = w / th; K = np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3) + np.sin(th)*K + (1-np.cos(th))*(K@K)


def interp_linear(anchors, sel, T):
    """anchors: [M,H,W,3] -> [T,H,W,3]"""
    M = anchors.shape[0]
    out = np.empty((T,)+anchors.shape[1:], dtype=anchors.dtype)
    for tt in range(T):
        if tt <= sel[0]: out[tt] = anchors[0]
        elif tt >= sel[-1]: out[tt] = anchors[-1]
        else:
            m = np.searchsorted(sel, tt, side="right") - 1
            u = (tt - sel[m]) / max(sel[m+1] - sel[m], 1)
            out[tt] = (1-u)*anchors[m] + u*anchors[m+1]
    return out


def interp_se3(anchors, sel, T, thresh=None):
    """对每对相邻锚点估计刚体运动 (R,t) 并用恒定体速度插值。"""
    M = anchors.shape[0]
    Rk, Tk = [], []
    for m in range(M-1):
        P = anchors[m].reshape(-1, 3); Q = anchors[m+1].reshape(-1, 3)
        R, t = kabsch_rigid(P, Q, thresh=thresh)
        Rk.append(R); Tk.append(t)
    out = np.empty((T,)+anchors.shape[1:], dtype=anchors.dtype)
    for tt in range(T):
        if tt <= sel[0]: out[tt] = anchors[0]
        elif tt >= sel[-1]: out[tt] = anchors[-1]
        else:
            m = np.searchsorted(sel, tt, side="right") - 1
            u = (tt - sel[m]) / max(sel[m+1] - sel[m], 1)
            R = so3_exp(u * so3_log(Rk[m])); t = u * Tk[m]
            out[tt] = (anchors[m].reshape(-1, 3) @ R.T + t).reshape(anchors.shape[1:])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--ckpt", default=os.environ.get("FOURC_CKPT", ""))
    ap.add_argument("--total", type=int, default=48)
    ap.add_argument("--cap", type=int, default=30)
    ap.add_argument("--M", type=int, default=15)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda")
    model = Arc.from_pretrained(args.ckpt).to(device).eval()
    paths_all = sorted(glob.glob(os.path.join(args.frames, "*.png")))
    T_avail = len(paths_all)
    print("frames=%d total=%d cap=%d M=%d" % (T_avail, args.total, args.cap, args.M), flush=True)

    q_idx = T_avail // 2
    # ---- 参考：官方预算 ----
    if T_avail > args.cap:
        idx_full = np.linspace(0, T_avail-1, args.cap).round().astype(int)
    else:
        idx_full = np.arange(T_avail)
    paths_full = [paths_all[i] for i in idx_full]
    tr_full, dt_full, prof_full, keys = run_4rc(model, paths_full, min(q_idx, len(paths_full)-1), device)
    _cam_ref = getattr(run_4rc, "last_cam", {}) or {}
    _imgs_ref = getattr(run_4rc, "last_imgs", None)
    print("ref: frames=%d dt=%.2fs keys=%s track_shape=%s" % (len(paths_full), dt_full, keys, tr_full.shape), flush=True)

    # ---- 锚点 ----
    idx_a = np.linspace(0, len(paths_full)-1, args.M).round().astype(int)
    paths_a = [paths_full[i] for i in idx_a]
    tr_a, dt_a, prof_a, _ = run_4rc(model, paths_a, int(np.argmin(np.abs(idx_a - min(q_idx, len(paths_full)-1)))), device)
    print("anchors: frames=%d dt=%.2fs track_shape=%s" % (len(paths_a), dt_a, tr_a.shape), flush=True)

    # ---- 重建到参考的 N 个时刻 ----
    scale = tr_full[0].reshape(-1, 3)
    errmask = np.isfinite(scale).all(1)
    lin = interp_linear(tr_a, idx_a, len(idx_full))
    med = np.nanmedian(np.abs(np.linalg.norm(tr_full.reshape(len(idx_full), -1, 3), axis=-1)), axis=1)
    th = float(np.nanmedian(med)) * 0.05 if np.isfinite(med).all() else None
    se3 = interp_se3(tr_a, idx_a, len(idx_full), thresh=th)
    def relerr(pred):
        num = np.linalg.norm(pred.reshape(len(idx_full), -1, 3) - tr_full.reshape(len(idx_full), -1, 3), axis=-1)
        den = np.linalg.norm(tr_full.reshape(len(idx_full), -1, 3), axis=-1)
        r = num / np.maximum(den, 1e-9)
        return float(np.nanmean(r)), float(np.nanpercentile(r, 50)), float(np.nanpercentile(r, 90)), float(np.nanmax(r))
    e_lin = relerr(lin); e_se3 = relerr(se3)
    print("linear recon: mean=%.4f p50=%.4f p90=%.4f max=%.4f" % e_lin, flush=True)
    print("SE(3)  recon: mean=%.4f p50=%.4f p90=%.4f max=%.4f" % e_se3, flush=True)

    _cam = _cam_ref
    np.savez(args.out, ref=tr_full, anchors=tr_a, lin=lin, se3=se3, sel=idx_a,
             idx_full=idx_full, dt_full=dt_full, dt_anchor=dt_a,
             err_lin=np.array(e_lin), err_se3=np.array(e_se3), thresh=0.0 if th is None else th,
             intr_full=_cam.get("intr", np.zeros(1, np.float32)),
             extr_full=_cam.get("extr", np.zeros(1, np.float32)),
             frames=np.asarray(_imgs_ref, np.uint8) if _imgs_ref is not None else np.zeros(1, np.uint8))
    print("SAVED", args.out, flush=True)


if __name__ == "__main__":
    main()
