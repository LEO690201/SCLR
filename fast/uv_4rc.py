"""从打补丁后的 4RC npz（含 intr_full/extr_full）算 2D 轨迹 uv[T,N,2]。"""
import os, sys, argparse, glob
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid", type=int, default=6)
    a = ap.parse_args()
    z = np.load(a.npz)
    tr = np.asarray(z["ref"], np.float32)          # [T,H,W,3]
    T, H, W, _ = tr.shape
    intr = np.asarray(z["intr_full"], np.float32) if "intr_full" in z.files else None
    extr = np.asarray(z["extr_full"], np.float32) if "extr_full" in z.files else None
    print("ref", tr.shape, "intr", None if intr is None else intr.shape, "extr", None if extr is None else extr.shape)
    if intr is None or extr is None or intr.size <= 4 or extr.size <= 4:
        print("NO_CAM"); return
    # 选查询像素网格
    ys = np.linspace(0.15 * H, 0.85 * H, a.grid).round().astype(int)
    xs = np.linspace(0.15 * W, 0.85 * W, a.grid).round().astype(int)
    pts = [tr[0, y, x] for y in ys for x in xs]         # 世界系 3D
    P = np.stack(pts, 0)                                 # [N,3]
    uv = np.full((T, len(P), 2), np.nan, np.float32)
    for t in range(T):
        E = extr[t] if extr.ndim == 3 else extr
        K = intr[t] if intr.ndim == 3 else intr
        if E.shape[0] == 4 and E.shape[1] == 4:
            Pw = np.concatenate([P, np.ones((len(P), 1))], 1) @ E.T
        else:
            Pw = P @ E[:3, :3].T + E[:3, 3]
        zc = np.maximum(Pw[:, 2], 1e-6)
        u = K[0, 0] * Pw[:, 0] / zc + K[0, 2]
        v = K[1, 1] * Pw[:, 1] / zc + K[1, 2]
        uv[t] = np.stack([u, v], 1)
    np.savez_compressed(a.out, uv=uv)
    print("saved", a.out, uv.shape, flush=True)

if __name__ == "__main__":
    main()
