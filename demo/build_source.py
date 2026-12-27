#!/usr/bin/env python3
"""构建 2D 轨迹可视化视频、对比网格、关键帧和 manifest。

素材包由用户通过 VIZ2_PACK 指定，包含：
  OmniX : uv_{key}_{arm}.npz   + frames_{key}_{arm}.npz
  4RC   : uv_4rc_{tag}_{arm}.npz + 4rcframes_{tag}_{arm}.npz
  Any4D : uv_4d_{key}_{arm}.npz  + a4dframes_{key}.npz
"""
import os, sys, json, glob, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PACK = os.environ.get("VIZ2_PACK", os.path.join(ROOT, "data", "visualization_pack"))
OUT = HERE

SCENES = [
    # id, 标题, omx key, 4rc tag, a4d key
    ("01", "PStudio clip00", "pstudio_00", "01", "pstudio_clip00"),
    ("02", "PStudio clip01", "pstudio_01", "02", "pstudio_clip01"),
    ("03", "DriveTrack clip00", "drivetrack_candidate100_v3_02", "03", "drivetrack_clip00"),
    ("04", "ADT clip01", "adt_hf_05", "06", "adt_hf_clip01"),
    ("05", "ADT clip00", "adt_hf_04", "05", "adt_hf_clip00"),
]
METHODS = [("omx", "OmniX"), ("4rc", "4RC"), ("a4d", "Any4D")]
ARMS = [("ref", "orig"), ("stu", "accel")]


def find_pair(method, scene, arm):
    sid, title, omx_key, r4tag, a4d_key = scene
    if method == "omx":
        uv = os.path.join(PACK, "uv_%s_%s.npz" % (omx_key, arm))
        fr = os.path.join(PACK, "frames_%s_%s.npz" % (omx_key, arm))
    elif method == "4rc":
        uv = os.path.join(PACK, "uv_4rc_%s_%s.npz" % (r4tag, arm))
        fr = os.path.join(PACK, "4rcframes_%s_%s.npz" % (r4tag, arm))
    else:
        uv = os.path.join(PACK, "uv_4d_%s_%s.npz" % (a4d_key, arm))
        # Any4D 帧命名用 dataset tag（adt_hf -> adt），做个回退
        cands = [os.path.join(PACK, "a4dframes_%s.npz" % a4d_key),
                 os.path.join(PACK, "a4dframes_%s.npz" % a4d_key.replace("adt_hf", "adt"))]
        fr = next((c for c in cands if os.path.exists(c)), cands[0])
    return (uv, fr) if (os.path.exists(uv) and os.path.exists(fr)) else (None, None)


def main():
    sys.path.insert(0, HERE)
    from render_track2d import render, motion_ids
    vdir = os.path.join(OUT, "videos"); os.makedirs(vdir, exist_ok=True)
    fdir = os.path.join(OUT, "frames"); os.makedirs(fdir, exist_ok=True)
    ddir = os.path.join(OUT, "data"); os.makedirs(ddir, exist_ok=True)
    manifest = {"scenes": [], "methods": [m[1] for m in METHODS], "arms": [a[1] for a in ARMS],
                "note": "2D overlay: RGB frame + query points + cross-frame trails (past 14 frames); original vs accelerated"}
    for scene in SCENES:
        sid, title, *_ = scene
        entry = {"id": sid, "title": title, "cells": []}
        for method, mlabel in METHODS:
            # 该 (场景, 方法) 的查询点：用 ref 的 2D 位移选"动态点"，两臂共用同一批
            ref_uv, ref_fr = find_pair(method, scene, "ref")
            ids = motion_ids(np.load(ref_uv)["uv"], k=18) if ref_uv else None
            for arm, alabel in ARMS:
                uv, fr = find_pair(method, scene, arm)
                tag = "%s_%s_%s" % (sid, method, arm)
                if uv is None:
                    entry["cells"].append({"method": mlabel, "arm": alabel, "status": "missing"}); continue
                out = os.path.join(vdir, "%s_%s.mp4" % (tag, title.replace(" ", "_")))
                render(fr, uv, out, label="%s (%s)" % (mlabel, "original" if arm == "ref" else "accelerated"),
                       trail=14, maxpts=24, fps=10, scale=2, ids=ids)
                # 关键帧与数据
                uvz = np.load(uv); uv_o = uvz["uv"]
                frame_i = uv_o.shape[0] // 2
                kf = os.path.join(fdir, "%s_%s_t%02d.png" % (tag, title.replace(" ", "_"), frame_i))
                png = out.replace(".mp4", "_t%02d.png" % (uv_o.shape[0] // 2))
                if os.path.exists(png):
                    os.replace(png, kf)
                np.savez_compressed(os.path.join(ddir, "%s.npz" % tag), uv=uv_o.astype(np.float32),
                                    qframe=np.asarray(uvz["qframe"]) if "qframe" in uvz.files else np.zeros(uv_o.shape[1], int))
                entry["cells"].append({"method": mlabel, "arm": alabel, "file": os.path.basename(out),
                                       "n_frames": int(uv_o.shape[0]), "n_points": int(uv_o.shape[1]),
                                       "keyframe": os.path.basename(kf)})
                print("[render]", tag, title, uv_o.shape, flush=True)
        manifest["scenes"].append(entry)
    json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=1, ensure_ascii=False)
    print("BUILD_DONE")


if __name__ == "__main__":
    main()
