"""本地重建 4RC 的输入画布（与其 load_images(size=512, patch_size=14) 一致）：
   resize 长边->512（LANCZOS）后中心裁剪到 patch 倍数；帧子集 idx = round(linspace(0,N-1,cap))。
用法: python make_4rc_frames.py --native DIR --cap 30 --out frames.npz
"""
import argparse, glob, os
import numpy as np
from PIL import Image

def resize_long(img, size):
    S = max(img.size)
    interp = Image.LANCZOS if S > size else Image.BICUBIC
    new = tuple(int(round(x * size / S)) for x in img.size)
    return img.resize(new, interp)

def prep(img, size=512, patch=14, square_ok=False):
    img = resize_long(img, size)
    W, H = img.size
    cx, cy = W // 2, H // 2
    halfw = ((2 * cx) // patch) * patch // 2
    halfh = ((2 * cy) // patch) * patch // 2
    if not square_ok and W == H:
        halfh = 3 * halfw // 4
    return img.crop((cx - halfw, cy - halfh, cx + halfw, cy + halfh))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--native", required=True)
    ap.add_argument("--cap", type=int, default=30)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pngs = sorted(glob.glob(os.path.join(a.native, "*.png")))
    n = len(pngs)
    idx = np.linspace(0, n - 1, a.cap).round().astype(int) if n > a.cap else np.arange(n)
    fr = [np.asarray(prep(Image.open(pngs[i]).convert("RGB"))) for i in idx]
    fr = np.stack(fr, 0).astype(np.uint8)
    np.savez_compressed(a.out, frames=fr)
    print("saved", a.out, fr.shape)

if __name__ == "__main__":
    main()
