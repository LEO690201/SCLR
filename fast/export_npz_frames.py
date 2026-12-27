"""把 pstudio / adt_hf / drivetrack 的 npz 解码成 PNG 帧目录，供 4RC / Any4D 补充实验使用。"""
import os, sys, argparse, glob, io
import numpy as np
import PIL.Image

ROOT = os.environ.get("OMNIX_DATA_ROOT", "./data/tapvid3d")
DATASETS = {"pstudio": "pstudio", "adt_hf": "adt_hf/adt",
            "drivetrack_candidate100_v3": "drivetrack_candidate100_v3"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fs = sorted(glob.glob(os.path.join(ROOT, DATASETS[a.dataset], "*.npz")))[:a.n]
    os.makedirs(a.out, exist_ok=True)
    for i, f in enumerate(fs):
        z = np.load(f, allow_pickle=True)
        imgs = z["images_jpeg_bytes"]
        cdir = os.path.join(a.out, "clip%02d" % i)
        os.makedirs(cdir, exist_ok=True)
        k = min(a.frames, len(imgs))
        for t in range(k):
            PIL.Image.open(io.BytesIO(bytes(imgs[t]))).convert("RGB").save(
                os.path.join(cdir, "frame_%04d.png" % t))
        print("[export] %s -> %s (%d frames)" % (os.path.basename(f)[:40], cdir, k), flush=True)
    print("EXPORT_DONE %d clips" % len(fs))


if __name__ == "__main__":
    main()
