"""从 Any4D 的稠密 pts3d（~/viz_pack/a4d_*.npz 的 tracks）算 2D 轨迹 uv[T,N,2]。"""
import os, sys, glob, argparse
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.expanduser("~/viz_pack"))
    ap.add_argument("--out", default=os.path.expanduser("~/viz2d"))
    ap.add_argument("--grid", type=int, default=5)
    ap.add_argument("--stride", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(a.dir, "a4d_*.npz"))):
        tag = os.path.basename(f)[4:-4]        # <ds>_clipNN_<arm>
        z = np.load(f)
        tr = np.asarray(z["tracks"], np.float32)   # [T,H,W,3] dense
        if tr.ndim != 4 or tr.shape[-1] != 3:
            print("skip shape", f, tr.shape); continue
        T, H, W, _ = tr.shape
        ys = np.linspace(0.2 * H, 0.8 * H, a.grid).round().astype(int)
        xs = np.linspace(0.2 * W, 0.8 * W, a.grid).round().astype(int)
        pts = np.stack([tr[0, y, x] for y in ys for x in xs], 0)    # [N,3]
        uv = np.full((T, len(pts), 2), np.nan, np.float32)
        for t in range(T):
            cloud = tr[t][::a.stride, ::a.stride, :].reshape(-1, 3)     # 下采样点云
            yy, xx = np.meshgrid(np.arange(0, H, a.stride), np.arange(0, W, a.stride), indexing="ij")
            yy = yy.reshape(-1); xx = xx.reshape(-1)
            for i, p in enumerate(pts):
                d = ((cloud - p) ** 2).sum(1)
                k = int(np.argmin(d))
                uv[t, i, 0] = xx[k]; uv[t, i, 1] = yy[k]
        np.savez_compressed(os.path.join(a.out, "uv_4d_%s.npz" % tag), uv=uv)
        print("[a4d uv]", tag, tr.shape, "->", uv.shape, flush=True)
    print("UV_A4D_DONE")

if __name__ == "__main__":
    main()
