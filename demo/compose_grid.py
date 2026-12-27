#!/usr/bin/env python3
"""把 6 个 2D 尾迹视频拼成 2×3 网格（行=original/accelerated，列=OmniX/4RC/Any4D）。"""
import argparse, subprocess, shutil, os, sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cell-w", type=int, default=640)
    ap.add_argument("--cell-h", type=int, default=360)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("inputs", nargs=6)
    a = ap.parse_args()
    ff = shutil.which("ffmpeg") or "ffmpeg"
    parts = []
    for i in range(6):
        parts.append("[%d:v]trim=end_frame=%d,setpts=PTS-STARTPTS,scale=%d:%d:force_original_aspect_ratio=decrease,"
                     "pad=%d:%d:(ow-iw)/2:(oh-ih)/2:black,setsar=1[c%d]"
                     % (i, a.frames, a.cell_w, a.cell_h, a.cell_w, a.cell_h, i))
    parts.append("[c0][c1][c2]hstack=3[top]")
    parts.append("[c3][c4][c5]hstack=3[bot]")
    parts.append("[top][bot]vstack=2[v]")
    cmd = [ff, "-y", "-loglevel", "error"]
    for f in a.inputs:
        cmd += ["-i", f]
    cmd += ["-filter_complex", ";".join(parts), "-map", "[v]", "-r", str(a.fps),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", a.out]
    r = subprocess.run(cmd)
    print("grid:", a.out, "rc", r.returncode)

if __name__ == "__main__":
    main()
