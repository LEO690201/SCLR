"""补充实验（换基模）：Any4D —— "时间锚点 + 重建（线性 vs SE(3)）"配方。

流程（两个运行都以同一参考帧为首帧，故世界系 gauge 相同）：
  1) 用全部 T 帧跑 Any4D => 参考 4D 点场 {P_t}
  2) 只用 M 个锚点帧跑     => 锚点点场 {P_a}
  3) 线性 / SE(3) 把锚点插值到全部时刻，与参考比较 + 记录耗时
"""
import os, sys, glob, json, time
import numpy as np

# r17j2: 权重是用 numpy 2.x 序列化的（引用 numpy._core），而 torch 2.2 需要 numpy 1.x
#         这里把 numpy._core 系列名字映射回 numpy.core，使反序列化可用。
import sys as _sys
import numpy as _np
if not hasattr(_np, "_core"):
    import numpy.core as _npc
    import numpy.core.multiarray as _npca
    import numpy.core.numeric as _npcn
    import numpy.core.umath as _npcu  # numpy 1.x 里 umath 是 C 扩展
    import numpy.core._multiarray_umath as _npcm
    import numpy.core._exceptions as _npce
    _sys.modules.setdefault("numpy._core", _npc)
    _sys.modules.setdefault("numpy._core.multiarray", _npca)
    _sys.modules.setdefault("numpy._core.numeric", _npcn)
    _sys.modules.setdefault("numpy._core.umath", _npcu)
    _sys.modules.setdefault("numpy._core._multiarray_umath", _npcm)
    _sys.modules.setdefault("numpy._core._exceptions", _npce)
import torch
# 离线修复：torch.hub 即使命中本地缓存也会访问 github 校验，这里禁掉该校验
try:
    import torch.hub as _th
    _th._validate_not_a_forked_repo = lambda *a, **k: None
except Exception:
    pass

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("ANY4D_ROOT", os.path.join(_REPO_ROOT, "external", "Any4D"))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from supp_4rc import interp_linear, interp_se3


def build_model(ckpt, device):
    from any4d.models import init_model
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=os.path.join(ROOT, "configs"), version_base=None):
        cfg = compose(config_name="train",
                      overrides=["machine=local", "model=any4d",
                                 "model.encoder.uses_torch_hub=false", "model/task=images_only"])
    model = init_model(cfg.model.model_str, cfg.model.model_config)
    st = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = st.get("model", st)
    print("load_state_dict:", model.load_state_dict(sd, strict=False), flush=True)
    return model.to(device).eval()


def run_any4d(model, paths, device, res=(518, 336)):
    from any4d.utils.image import load_images
    from any4d.utils.inference import loss_of_one_batch_multi_view
    views = load_images(paths, size=res, verbose=False, norm_type="dinov2",
                        patch_size=14, compute_moge_mask=False)
    try:
        run_any4d.imgs_by_T = getattr(run_any4d, 'imgs_by_T', {})
        run_any4d.imgs_by_T[len(views)] = [np.asarray(v['img'][0].permute(1, 2, 0).cpu().numpy(), np.uint8) for v in views]
    except Exception:
        pass
    # 热身一次（warmup），第二次才计时
    for _ in range(2):
        t0 = time.time()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = loss_of_one_batch_multi_view(views, model, None, device, use_amp=True, amp_dtype="bf16")
        dt = time.time() - t0
    pts = []
    for i in range(len(paths)):
        p = out["pred%d" % (i + 1)]["pts3d"]
        if isinstance(p, (list, tuple)):
            p = p[0]
        p = p.float().cpu().numpy()
        if p.ndim == 4:
            p = p[0]
        pts.append(p)
    return np.stack(pts, 0), dt


def main():
    H = os.path.expanduser("~")
    dev = torch.device("cuda")
    ckpt = os.environ.get(
        "ANY4D_CKPT",
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "checkpoints", "Any4D", "any4d_4v_combined.pth"),
    )
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(f"Any4D checkpoint not found: {ckpt}; set ANY4D_CKPT")
    model = build_model(ckpt, dev)
    ROOTD = os.environ.get("SUPP_ROOT", os.path.join(H, "4rc_data"))
    clips = sorted(glob.glob(os.path.join(ROOTD, "clip*")))[:int(os.environ.get("SUPP_CLIPS", "8"))]
    Ms = [int(x) for x in os.environ.get("SUPP_ANCHORS", "8,12,16,20").split(",") if x.strip()]
    res = {}
    for cdir in clips:
        name = os.path.basename(cdir)
        pngs = sorted(glob.glob(os.path.join(cdir, "*.png")))
        if len(pngs) < 40:
            continue
        mid = len(pngs) // 2
        # 参考运行：以中间帧为首帧，其余按时间顺序
        order = [mid] + [i for i in range(0, len(pngs), 2) if i != mid]   # 隔帧取，控制显存
        paths_full = [pngs[i] for i in order]
        ref, dt_full = run_any4d(model, paths_full, dev)
        T = len(paths_full)
        print("%s: full T=%d dt=%.1fs pts=%s" % (name, T, dt_full, ref.shape), flush=True)
        den = np.linalg.norm(ref, axis=-1)
        for M in Ms:
            sel = np.linspace(1, T - 1, M - 1).round().astype(int)      # 首帧固定为参考帧
            sel = np.unique(np.concatenate([[0], sel]))
            paths_a = [paths_full[i] for i in sel]
            anc, dt_a = run_any4d(model, paths_a, dev)
            lin = interp_linear(anc, sel, T)
            se3 = interp_se3(anc, sel, T, thresh=0.05 * float(np.nanmedian(np.abs(den))))
            def st(p):
                num = np.linalg.norm(p - ref, axis=-1)
                r = num / np.maximum(den, 1e-9)
                return [float(np.nanmean(r)), float(np.nanpercentile(r, 50)), float(np.nanpercentile(r, 90))]
            L, S = st(lin), st(se3)
            _viz = os.environ.get("VIZ_OUT", "")
            if _viz and M == int(os.environ.get("VIZ_M", "16")):
                os.makedirs(_viz, exist_ok=True)
                _fr = getattr(run_any4d, 'imgs_by_T', {}).get(int(T))
                if _fr is not None:
                    np.savez_compressed(os.path.join(_viz, "a4dframes_%s_%s.npz" % (os.environ.get("VIZ_TAG","x"), name)),
                                        frames=np.asarray(_fr, np.uint8))
                for _arm, _arr in (("ref", ref), ("stu", lin)):
                    np.savez_compressed(os.path.join(_viz, "a4d_%s_%s_%s.npz" % (os.environ.get("VIZ_TAG","x"), name, _arm)),
                                        tracks=np.asarray(_arr, np.float32), sel=np.asarray(sel, np.int32))
                print("  [viz] saved ref/stu for", name, flush=True)
            res["%s_M%d" % (name, M)] = dict(M=int(len(sel)), dt_ref=dt_full, dt_anchor=dt_a,
                                             lin=L, se3=S, speedup=dt_full / max(dt_a, 1e-9), T=T)
            print("  M=%-3d ref=%.1fs anc=%.1fs (%.2fx) lin mean=%.4f p50=%.4f p90=%.4f | se3 mean=%.4f p90=%.4f"
                  % (len(sel), dt_full, dt_a, dt_full / max(dt_a, 1e-9), L[0], L[1], L[2], S[0], S[2]), flush=True)
    output_path = os.environ.get(
        "SCLR_OUTPUT",
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "outputs", "supp_any4d.json"),
    )
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(res, handle, indent=1)
    print("ANY4D_SUPP_DONE", output_path)


if __name__ == "__main__":
    main()
