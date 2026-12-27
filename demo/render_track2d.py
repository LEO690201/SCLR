"""把 (RGB 帧 + 2D 轨迹) 渲染成 demo/论文图风格的视频：
   在画面上画查询点（彩色圆点）+ 它们过去若干帧的尾迹折线；可选标题/时间戳。

输入:
  frames npz:  frames [S,H,W,3] uint8
  uv npz:      uv [T,N,2] float32（像素坐标）, 可选 qframe [N]
输出:
  MP4（H.264）+ 关键帧 PNG
管线:  numpy/PIL 画图 -> PNG 序列 -> ffmpeg libx264
"""
import argparse, os, subprocess, shutil
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PALETTE = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180),
           (70, 240, 240), (240, 50, 230), (210, 245, 60), (0, 128, 128), (170, 110, 40),
           (128, 0, 0), (170, 255, 195), (128, 128, 0), (0, 0, 128), (255, 225, 25),
           (250, 190, 190), (0, 0, 0), (255, 250, 200), (60, 130, 0), (128, 128, 128)]


def get_font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            try: return ImageFont.truetype(p, size)
            except Exception: pass
    return ImageFont.load_default()


def draw_frame(img, uv_t, trail_uv, qframes, ids, label="", t=None, trail=14, r=4, scale=2):
    H, W = img.shape[:2]
    im = Image.fromarray(img).convert("RGB")
    if scale != 1:
        im = im.resize((W * scale, H * scale), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    S = scale
    # 尾迹：过去 trail 帧的折线（越新越亮/越粗）
    n0 = max(0, len(trail_uv) - trail)
    for j, qi in enumerate(ids):
        col = PALETTE[qi % len(PALETTE)]
        pts = trail_uv[n0:, j, :] * S
        for k in range(len(pts) - 1):
            if not (np.isfinite(pts[k]).all() and np.isfinite(pts[k + 1]).all()):
                continue
            a = (k + 1) / max(len(pts) - 1, 1)
            c = tuple(int(v * (0.35 + 0.65 * a)) for v in col)
            w = max(1, int(round((1 + 2 * a) * S / 2)))
            d.line([tuple(pts[k]), tuple(pts[k + 1])], fill=c, width=w)
        # 查询帧标记（白框）
        qf = int(qframes[j]) if qframes is not None and j < len(qframes) else -1
        if t is not None and qf == t:
            p = uv_t[j] * S
            if np.isfinite(p).all():
                d.rectangle([p[0] - 3 * S, p[1] - 3 * S, p[0] + 3 * S, p[1] + 3 * S], outline=(255, 255, 255), width=2)
        # 当前点
        p = uv_t[j] * S
        if np.isfinite(p).all() and -20 <= p[0] <= W * S + 20 and -20 <= p[1] <= H * S + 20:
            d.ellipse([p[0] - r * S - 1, p[1] - r * S - 1, p[0] + r * S + 1, p[1] + r * S + 1],
                      fill=(255, 255, 255))
            d.ellipse([p[0] - r * S, p[1] - r * S, p[0] + r * S, p[1] + r * S], fill=col)
    if label:
        f = get_font(int(15 * S / 2) if S > 1 else 12)
        tw = d.textlength(label, font=f)
        d.rectangle([0, 0, tw + 14, (24 * S // 2) + 6], fill=(0, 0, 0))
        d.text((7, 4), label, fill=(255, 255, 255), font=f)
    if t is not None:
        f = get_font(11 * S // 2 if S > 1 else 10)
        txt = "t=%d" % t
        tw = d.textlength(txt, font=f)
        d.rectangle([W * S - tw - 14, 0, W * S, (22 * S // 2) + 4], fill=(0, 0, 0))
        d.text((W * S - tw - 7, 4), txt, fill=(255, 255, 255), font=f)
    return np.asarray(im)


def render(frames_npz, uv_npz, out, label="", trail=14, maxpts=24, fps=10, scale=2, ids=None):
    frames = np.load(frames_npz)["frames"]
    z = np.load(uv_npz)
    uv = np.asarray(z["uv"], np.float32)
    T, N, _ = uv.shape
    qframes = np.asarray(z["qframe"]) if "qframe" in z.files else None
    if ids is None:
        ids = np.linspace(0, N - 1, min(maxpts, N)).round().astype(int)
    else:
        ids = np.asarray(ids)
        ids = np.unique(np.clip(ids, 0, N - 1))
    sub = uv[:, ids, :]
    qf = qframes[ids] if qframes is not None else None
    tmp = out + ".frames"
    shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    n = min(T, len(frames))
    for t in range(n):
        img = draw_frame(frames[t], sub[t], sub[:t + 1], qf, ids, label=label, t=t, trail=trail, scale=scale)
        Image.fromarray(img).save(os.path.join(tmp, "f%04d.png" % t))
    ff = shutil.which("ffmpeg") or "ffmpeg"
    subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(fps), "-i",
                    os.path.join(tmp, "f%04d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", out], check=False)
    # 关键帧（视频中点）作为 PNG 留档
    mid = n // 2
    Image.fromarray(draw_frame(frames[mid], sub[mid], sub[:mid + 1], qf, ids, label=label, t=mid,
                               trail=trail, scale=scale)).save(out.replace(".mp4", "_t%02d.png" % mid))
    shutil.rmtree(tmp, ignore_errors=True)
    return out


def motion_ids(uv, k=20):
    """挑 2D 位移最大的 k 个查询点（动态物体上的点）。"""
    u = np.asarray(uv, np.float32)
    d = np.linalg.norm(u[-1] - u[0], axis=1)
    d = np.nan_to_num(d, nan=0.0)
    order = np.argsort(-d)[:k]
    return np.sort(order)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True); ap.add_argument("--uv", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--label", default="")
    ap.add_argument("--trail", type=int, default=14); ap.add_argument("--maxpts", type=int, default=24)
    ap.add_argument("--fps", type=int, default=10); ap.add_argument("--scale", type=int, default=2)
    a = ap.parse_args()
    print("wrote", render(a.frames, a.uv, a.out, a.label, a.trail, a.maxpts, a.fps, a.scale))


if __name__ == "__main__":
    main()
