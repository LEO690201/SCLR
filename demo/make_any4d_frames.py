"""本地重建 Any4D 的输入画布（与其 load_images 的 resize 完全一致）：
   order = [mid] + [i for i in range(0,n,2) if i != mid]  (n=48 -> T=24)
   frame = native PNG resized (PIL, LANCZOS) 到 (W,H)（由数据集长宽比决定的固定映射）
用法: python make_any4d_frames.py --native DIR --size 518x294 --out frames.npz
"""
import argparse, glob, os
import numpy as np
from PIL import Image

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--native", required=True)
    ap.add_argument("--size", required=True, help="WxH")
    ap.add_argument("--out", required=True)
    ap.add_argument("--T", type=int, default=0)
    a = ap.parse_args()
    W, H = [int(x) for x in a.size.lower().split("x")]
    pngs = sorted(glob.glob(os.path.join(a.native, "*.png")))
    n = len(pngs)
    mid = n // 2
    order = [mid] + [i for i in range(0, n, 2) if i != mid]
    if a.T and len(order) > a.T:
        order = order[:a.T]
    fr = []
    for i in order:
        im = Image.open(pngs[i]).convert("RGB").resize((W, H), Image.LANCZOS)
        fr.append(np.asarray(im))
    fr = np.stack(fr, 0).astype(np.uint8)
    np.savez_compressed(a.out, frames=fr)
    print("saved", a.out, fr.shape, "native", n, "order", len(order))

if __name__ == "__main__":
    main()
