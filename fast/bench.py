#!/usr/bin/env python3
"""Latency + quality benchmark for OmniX inference acceleration.

Examples
--------
    python bench.py --dataset drivetrack --n-clips 3 --seq-len 16 --profile
    python bench.py --quality --dataset drivetrack --n-clips 10 --seq-len 16
    python bench.py --seq-len 64 --n-clips 1 --repeats 3
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from omxfast import data as omdata  # noqa: E402
from omxfast import metrics as ommetrics  # noqa: E402
from omxfast import worldtrack as omwt  # noqa: E402
from omxfast import model as ommodel  # noqa: E402
from omxfast.timing import ModuleTimer, WallClock, peak_memory_gb  # noqa: E402

DEFAULT_DATA = os.environ.get("OMNIX_DATA_ROOT", "./data/tapvid3d")
DEFAULT_RESULTS = str(HERE / "results")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="drivetrack")
    p.add_argument("--data-root", default=DEFAULT_DATA)
    p.add_argument("--n-clips", type=int, default=3)
    p.add_argument("--clip-index", type=int, default=0, help="start index into the sorted clip list")
    p.add_argument("--seq-len", type=int, default=16)
    p.add_argument("--t-start", type=int, default=0)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--beta-grid", type=int, default=65)
    p.add_argument("--beta-mode", default="beta", choices=["beta", "gamma"])
    p.add_argument("--beta-ckpt", default="", help="启用 β 路径(28维响应系数)的头权重")
    p.add_argument("--device", default="cuda")
    p.add_argument("--profile", action="store_true", help="per-module CUDA-event attribution")
    p.add_argument("--profile-blocks", action="store_true", help="per-backbone-block CUDA-event attribution")
    p.add_argument("--profile-under", default=None,
                   help="hook every submodule under this dotted path (e.g. net.st_mod)")
    p.add_argument("--profile-depth", type=int, default=2,
                   help="max extra depth below --profile-under")
    p.add_argument("--quality", action="store_true", help="compute tracking metrics")
    p.add_argument("--wt-queries", default="official", choices=["official", "frame0"],
                   help="official = 每个点用它自己的 query 时刻（OmniX 论文 Table 1 契约）；"
                        "frame0 = WorldTrack/4RC 全体首帧可见点")
    p.add_argument("--protocol", default="worldtrack", choices=["worldtrack", "tapvid3d"],
                   help="worldtrack = the protocol OmniX reports in its paper "
                        "(frame-0 queries, Sim(3)+RANSAC, fixed metric thresholds); "
                        "tapvid3d = the in-repo evaluate_trajectory recipe")
    p.add_argument("--max-queries", type=int, default=None)
    p.add_argument("--out", default=DEFAULT_RESULTS)
    p.add_argument("--tag", default="baseline")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--torch-profile", action="store_true", help="torch.profiler kernel-level table + chrome trace")
    p.add_argument("--compile", default="none", choices=["none", "default", "reduce-overhead", "max-autotune"],
                   help="torch.compile 模式（reduce-overhead 会启用 CUDA graphs）")
    p.add_argument("--dump", default=None, help="save predictions of every clip into this .npz (parity checks)")
    p.add_argument("--precision", default="release", choices=["release", "bf16", "bf16-all"],
                   help="release = exact official autocast boundaries; "
                        "bf16 = wrap the whole forward in bf16 autocast (this only reaches the "
                        "ST module, because the heads explicitly disable autocast)")
    return p.parse_args()


def _gpu_util() -> str:
    """当前可见 GPU 的利用率（用于标注计时是否被争用污染）。"""
    try:
        import subprocess

        idx = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        out = subprocess.run(
            ["nvidia-smi", "-i", idx, "--query-gpu=utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        return out or "?"
    except Exception:  # noqa: BLE001
        return "?"


def build_batch(images, seq_len):
    ii = torch.from_numpy(
        np.stack(
            [np.arange(seq_len), np.zeros(seq_len, dtype=np.int64), np.arange(seq_len), np.arange(seq_len)],
            axis=1,
        )
    ).to(images.device)
    return {"image": images, "image_info": ii.unsqueeze(0)}


class _Ctx:
    """Null-context or a bf16 autocast wrapper around a single forward call."""

    def __init__(self, mode: str):
        self.mode = mode

    def __enter__(self):
        if self.mode == "bf16":
            self._ac = torch.autocast("cuda", dtype=torch.bfloat16)
            self._ac.__enter__()
        return self
    def __exit__(self, *exc):
        if self.mode == "bf16":
            return self._ac.__exit__(*exc)
        return False


def _install_autocast_override():
    """Upgrade every ``autocast(..., enabled=False)`` in the official code to bf16.

    Probe-only: the release explicitly disables autocast for DualDPT, the offset
    head and the trajectory field.  This lets us measure the ceiling and the
    quality cost of running the geometry decoder in bf16.
    """
    import torch as _t

    def make(orig):
        def patched(*args, **kwargs):
            if kwargs.get("enabled") is False:
                kwargs = dict(kwargs)
                kwargs["enabled"] = True
                kwargs["dtype"] = torch.bfloat16
                if args:
                    kwargs.setdefault("device_type", args[0])
                    args = args[1:]
            return orig(*args, **kwargs)

        return patched

    _t.autocast = make(_t.autocast)
    if hasattr(_t, "amp") and hasattr(_t.amp, "autocast"):
        _t.amp.autocast = make(_t.amp.autocast)


_BF16_SITES = set()


def _resolve_bf16_sites(names):
    """把语义名(dpt/offset)解析成**当前源码**里的行号。

    原实现按硬编码行号匹配, 但我后续改动 model.py 会让行号移位,
    导致 OMNIX_BF16_SITES=313 静默失效(实测两次运行输出完全相同)。
    这里改为每次运行时从源码文本重新定位, 使其对代码改动免疫。
    """
    import re as _re
    root = os.environ.get("OMNIX_ROOT", "")
    cand = Path(root) / "src" / "models" / "model.py"
    if not cand.exists():
        return set()
    lines = cand.read_text().splitlines()
    sites = {}
    for i, l in enumerate(lines):
        if "autocast" in l and "enabled=False" in l:
            ctx = " ".join(lines[i:i + 4])
            if "offset_head" in ctx:
                sites["offset"] = i + 1
            elif ("_process_depth_head" in ctx or "_process_camera_estimation" in ctx
                  or "_process_ray_pose" in ctx):
                sites["dpt"] = i + 1
    want = [x.strip() for x in names if x.strip()]
    out = set()
    for w in want:
        if w.isdigit():
            out.add(int(w))          # 兼容旧的数字写法
        elif w in sites:
            out.add(sites[w])
    if want:
        print(f"[bench] bf16 sites 语义解析: 请求={want} 可用={sites} -> 行号={sorted(out)}", flush=True)
    return out


def _install_site_override(sites):
    """把指定调用点的 autocast(enabled=False) 升级成 bf16(sites 为行号集合)。"""
    import torch as _t
    global _BF16_SITES
    _BF16_SITES = {int(x) for x in sites if str(x).strip().isdigit()}

    def make(orig):
        def patched(*args, **kwargs):
            if kwargs.get("enabled") is False:
                fr = sys._getframe(1)
                if fr.f_lineno in _BF16_SITES and "model.py" in fr.f_code.co_filename:
                    kwargs = dict(kwargs)
                    kwargs["enabled"] = True
                    kwargs["dtype"] = torch.bfloat16
                    if args:
                        kwargs.setdefault("device_type", args[0])
                        args = args[1:]
                else:
                    if args:
                        kwargs = dict(kwargs)
                        kwargs.setdefault("device_type", args[0])
                        args = args[1:]
            return orig(*args, **kwargs)

        return patched

    _t.autocast = make(_t.autocast)
    if hasattr(_t, "amp") and hasattr(_t.amp, "autocast"):
        _t.amp.autocast = make(_t.amp.autocast)


def _to_fp32(x):
    """递归把 bf16 张量转回 float32(保持容器结构)。"""
    if torch.is_tensor(x):
        return x.float() if x.dtype == torch.bfloat16 else x
    if isinstance(x, tuple):
        return tuple(_to_fp32(v) for v in x)
    if isinstance(x, list):
        return [_to_fp32(v) for v in x]
    if isinstance(x, dict):
        return {k: _to_fp32(v) for k, v in x.items()}
    return x


def _wrap_bf16_modules(model, names):
    """把指定子模块的 forward 包进 bf16 autocast, 输出转回 float32。

    这些模块(backbone / st_mod / head)在官方代码里天然跑 fp32,
    因此 bf16-all 从未触及它们。用于实测它们能否降精度。
    """
    import functools

    done = []
    for name in names:
        sub = getattr(model.net, name, None)
        if sub is None:
            print(f"[bf16-wrap] 跳过不存在的模块 {name}", flush=True)
            continue
        orig = sub.forward

        @functools.wraps(orig)
        def fwd(*a, __o=orig, **kw):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = __o(*a, **kw)
            return _to_fp32(out)

        sub.forward = fwd
        done.append(name)
    print(f"[bf16-wrap] 模块级 bf16: {done}", flush=True)


def set_query_buf(clip):
    """r121: 把 query 像素索引写进 TrajectoryMod 的稀疏缓冲(仅 query-only 模式)。"""
    if os.environ.get("OMNIX_TRAJ_QUERY_ONLY", "0") != "1":
        return
    import sys as _sys
    _tr = _sys.modules.get("src.models.components.trajectory")
    if _tr is None or not hasattr(_tr, "_QBUF"):
        return
    # r694: 每个 clip 前复位稀疏状态，防止跨前向残留（S=48 的 delta_avg≈0 疑因在此）
    if hasattr(_tr, "_SPARSE_DONE"):
        _tr._SPARSE_DONE["v"] = False
    import numpy as _np
    H = int(clip.batch["image"].shape[3]); W = int(clip.batch["image"].shape[4])
    if len(clip.query_xy) == 0:
        _tr._QBUF.pop("idx", None); return
    xs = _np.clip(_np.round(clip.query_xy[:, 0]).astype(int), 0, W - 1)
    ys = _np.clip(_np.round(clip.query_xy[:, 1]).astype(int), 0, H - 1)
    idx = _np.unique(ys.astype("int64") * W + xs.astype("int64"))
    _tr._QBUF["idx"] = torch.from_numpy(idx).to(torch.long)
    # r1603: 记录每个查询的源时间（供 per-source 预算分配）
    try:
        _qt = clip.query_t
        _qt = _qt.detach().cpu() if torch.is_tensor(_qt) else torch.as_tensor(_qt)
        _tr._QBUF["qt"] = _qt.long().flatten()
    except Exception:
        _tr._QBUF.pop("qt", None)


def fill_sparse_map(clip):
    """r1262: 稀疏轨迹契约下，把 _QBUF["idx"] 变成 {flat_idx: column} 供 sample_tracks 用。"""
    import sys as _sys
    if os.environ.get("OMNIX_TRAJ_SPARSE_OUT", "0") not in ("1", "2"):
        omdata._SPARSE_MAP.clear()
        return
    _tr = _sys.modules.get("src.models.components.trajectory")
    if _tr is None or not hasattr(_tr, "_QBUF"):
        return
    idx = _tr._QBUF.get("idx")
    if idx is None:
        omdata._SPARSE_MAP.clear()
        return
    W = int(clip.batch["image"].shape[4])
    arr = idx.detach().cpu().numpy().astype("int64")
    omdata._SPARSE_MAP["W"] = W
    omdata._SPARSE_MAP["map"] = {int(v): i for i, v in enumerate(arr)}


def infer(model, batch, precision="release"):
    with _Ctx(precision):
        return model(batch)


def _git_commit(path, check_dirty=True):
    """取某个仓库的 commit(短哈希 + dirty 标记), 取不到则返回 'unknown'。"""
    import subprocess
    try:
        c = subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=20)
        if c.returncode != 0:
            return "unknown"
        sha = c.stdout.strip()
        if not check_dirty:
            return sha
        # 只看**已跟踪文件**的改动: __pycache__/*.so 等未跟踪文件不该算 dirty
        d = subprocess.run(["git", "-C", str(path), "status", "--porcelain",
                            "--untracked-files=no"],
                           capture_output=True, text=True, timeout=20)
        dirty = "+dirty" if d.stdout.strip() else ""
        return sha + dirty
    except Exception as e:
        return f"unknown({type(e).__name__})"


def run_manifest(args, cfg=None):
    """一次运行的可审计指纹(GPT 6.1): 代码 commit / 环境 / 实际生效配置。

    目的: 让每个 JSON 都能追溯到"当时是哪个 commit、哪组环境变量、
    哪些配置真的生效了", 从机制上消除"配置来源丢失"这类问题。
    """
    import platform as _pf
    envs = {k: v for k, v in os.environ.items() if k.startswith("OMNIX_")}
    man = {
        "omnnix_root": os.environ.get("OMNIX_ROOT", ""),
        "commit_method": _git_commit(os.environ.get("OMNIX_ROOT", ".")),
        "commit_bench": _git_commit(Path(__file__).resolve().parent.parent, check_dirty=False),
        "host": _pf.node(),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "precision": args.precision,
        "dataset": args.dataset,
        "protocol": args.protocol,
        "seq_len": args.seq_len,
        "n_clips": args.n_clips,
        "clip_index": args.clip_index,
        "repeats": args.repeats,
        "warmup": args.warmup,
        "env": envs,
        "cfg_overrides": [x for x in os.environ.get("OMNIX_CFG_OVERRIDES", "").split(",") if x.strip()],
    }
    # 实际生效的几何/配置关键量
    try:
        _bb = cfg.model.net.get("backbone_args", {})
        man["out_layers"] = list(_bb.get("out_layers", []) or [])
        man["alt_start"] = int(_bb.get("alt_start", -1))
        _st = cfg.model.net.get("st_mod_args", {})
        man["st_num_block"] = int(_st.get("num_block", -1))
        man["st_mask_attn_layer_idx"] = list(_st.get("mask_attn_layer_idx", []) or [])
        _oh = cfg.model.net.get("offset_head_args", {})
        man["offset_num_point"] = int(_oh.get("num_point", -1))
        man["offset_motion_field_num_level"] = int(_oh.get("motion_field_num_level", -1))
        man["patch_grid"] = [36, 20]
    except Exception as _e:
        man["cfg_error"] = str(_e)
    return man


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False

    if args.precision == "bf16-all":
        _req = [x for x in os.environ.get("OMNIX_BF16_SITES", "dpt,offset").split(",") if x.strip()]
        _sites = _resolve_bf16_sites(_req)
        print(f"[bench] bf16-all 站点(语义->行号): 请求={_req} 解析={sorted(_sites)} (空=等同 release)",
              flush=True)
        _install_site_override(sorted(_sites))

    dev = torch.device(args.device)
    if dev.type == "cuda":
        dev = torch.device(f"cuda:{dev.index or 0}")

    root = ommodel.prepare_import_path()
    print(f"[bench] OmniX root = {root}")
    print(f"[bench] host={platform.node()} torch={torch.__version__} device={dev}")

    _ov = [x for x in os.environ.get("OMNIX_CFG_OVERRIDES", "").split(",") if x.strip()]
    if _ov:
        print(f"[bench] cfg overrides: {_ov}", flush=True)
    with ommodel.composed_config(overrides=_ov or None) as cfg:
        st = cfg.model.net.st_mod_args
        bb = cfg.model.net.backbone_args
        print(f"[bench] ST embed_dim={st.embed_dim} num_block={st.num_block} topk={st.dynamic_topk} "
              f"resize={st.resize_factor}")
        print(f"[bench] backbone={bb.name} out_layers={list(bb.out_layers)} alt_start={bb.alt_start}")
        model = ommodel.build_model(cfg, device=dev)
        try:
            _lp = os.environ.get("OMNIX_LOAD_ST_OFF", "")
            if _lp and os.path.exists(_lp):
                _sd = torch.load(_lp, map_location="cpu")
                _info = model.net.load_state_dict(_sd, strict=False)
                print("[bench] 载入 ST/offset ckpt: %d 键, missing=%d unexpected=%d"
                      % (len(_sd), len(_info.missing_keys), len(_info.unexpected_keys)), flush=True)
            import omxfast.bb_gframe as _gfr
            _GFR_UNDO = _gfr.install_from_env(model)
        except Exception as _e:
            print("[bb-gframe] 跳过:", _e, flush=True)
        _wrap = [x.strip() for x in os.environ.get('OMNIX_BF16_WRAP','').split(',') if x.strip()]
        if _wrap:
            _wrap_bf16_modules(model, _wrap)

        if args.beta_ckpt:
            from omxfast.beta_path import install as _beta_install
            _beta_install(model, args.beta_ckpt, grid=args.beta_grid, mode=args.beta_mode)

    if args.compile != "none":
        import torch._dynamo as _dynamo

        _dynamo.config.suppress_errors = True
        print(f"[bench] torch.compile(mode={args.compile}) ...")
        model.net = torch.compile(model.net, mode=args.compile, dynamic=False)

    files = omdata.list_clips(args.data_root, args.dataset)
    print(f"[bench] {len(files)} clips available in {args.dataset}")
    subset = files[args.clip_index : args.clip_index + args.n_clips]
    if not subset:
        raise SystemExit("no clips selected")

    # ---------------------------------------------------------------- latency
    names = None
    if args.profile_blocks:
        try:
            n_blocks = len(model.net.backbone.pretrained.blocks)
        except AttributeError:
            n_blocks = 0
        names = [f"net.backbone.pretrained.blocks.{i}" for i in range(n_blocks)]
        names += ModuleTimer.DEFAULT_NAMES
        print(f"[bench] profiling {n_blocks} backbone blocks")
    if args.profile_under:
        prefix = args.profile_under
        base_depth = prefix.count(".") + 1
        extra = []
        try:
            sub = model
            for part in prefix.split("."):
                sub = getattr(sub, part)
        except AttributeError:
            raise SystemExit(f"no such module: {prefix}")
        for name, _ in sub.named_modules():
            if not name:
                continue
            full = f"{prefix}.{name}"
            if full.count(".") + 1 - base_depth > args.profile_depth:
                continue
            extra.append(full)
        names = (names or []) + extra
        print(f"[bench] profiling {len(extra)} modules under {prefix}")
    timer = ModuleTimer(model, names).attach() if (args.profile or args.profile_blocks or args.profile_under) else None
    wall = WallClock()
    per_clip = []

    for path in subset:
        clip = omdata.load_clip(
            path, dataset=args.dataset, t_start=args.t_start, seq_len=args.seq_len,
            device=dev, max_queries=args.max_queries,
        )
        if clip is None:
            print(f"[bench] skip {path.name} (no queries in window)")
            continue
        batch = clip.batch
        with torch.inference_mode():
            for _ in range(args.warmup):
                set_query_buf(clip)
                _ = infer(model, batch, args.precision)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            if timer:
                timer.reset()
            t0 = time.perf_counter()
            for _ in range(args.repeats):
                with wall:
                    set_query_buf(clip)
                    preds = infer(model, batch, args.precision)
                del preds
            torch.cuda.synchronize()
            e2e = time.perf_counter() - t0
        st = wall.stats()
        rec = {
            "clip": clip.name,
            "seq_len": clip.seq_len,
            "n_queries": clip.n_queries,
            "mean_ms": 1000.0 * e2e / args.repeats,
            # min 是对 GPU 争用最稳健的统计量：争用只会让某几次变慢
            "min_ms": st.get("min_ms", float("nan")),
            "median_ms": st.get("median_ms", float("nan")),
            "peak_gb": peak_memory_gb(),
            "gpu_util_before_after": _gpu_util(),
        }
        if timer:
            rec["profile"] = timer.report()
        per_clip.append(rec)
        print(f"[bench] {clip.name[:44]:44s} S={clip.seq_len:3d} N={clip.n_queries:4d} "
              f"mean={rec['mean_ms']:8.1f} ms  min={rec['min_ms']:8.1f} ms  "
              f"peak={rec['peak_gb']:.2f} GB")

    result = {
        "tag": args.tag,
        "config": vars(args),
        "host": platform.node(),
        "torch": torch.__version__,
        "per_clip": per_clip,
        "wall": wall.stats(),
    }

    if per_clip:
        result["mean_ms"] = float(np.mean([r["mean_ms"] for r in per_clip]))
        result["min_ms"] = float(np.min([r["min_ms"] for r in per_clip]))
        result["median_ms"] = float(np.median([r["median_ms"] for r in per_clip]))
        result["mean_peak_gb"] = float(np.mean([r["peak_gb"] for r in per_clip]))

    # ---------------------------------------------------------------- dump
    if args.dump:
        store = {}
        for path in subset:
            clip = omdata.load_clip(path, dataset=args.dataset, t_start=args.t_start,
                                    seq_len=args.seq_len, device=dev, max_queries=args.max_queries)
            if clip is None:
                continue
            _tm = int(os.environ.get("OMNIX_EVAL_TMAX", "0") or 0)
            if _tm > 0:
                _qt = clip.query_t
                _qt = _qt.detach().cpu().numpy() if torch.is_tensor(_qt) else np.asarray(_qt)
                _mk = _qt < _tm
                if int(_mk.sum()) >= 8:
                    clip.query_xy = clip.query_xy[_mk]
                    clip.query_t = clip.query_t[_mk]
                    clip.gt_tracks = clip.gt_tracks[:, _mk]
                    clip.gt_visible = clip.gt_visible[:, _mk]
            with torch.inference_mode():
                set_query_buf(clip)
                preds = infer(model, clip.batch, args.precision)
            for key in ("trajectory", "depth", "pose_enc", "pts3d", "intrinsics", "camera_pose"):
                if key in preds and torch.is_tensor(preds[key]):
                    store[f"{clip.name}::{key}"] = preds[key].detach().float().cpu().numpy()
            del preds
        Path(args.dump).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.dump, **store)
        print(f"[bench] dumped {len(store)} arrays -> {args.dump}")

    # ---------------------------------------------------------------- quality
    if args.torch_profile:
        first = None
        for path in subset:
            first = omdata.load_clip(path, dataset=args.dataset, t_start=args.t_start,
                                     seq_len=args.seq_len, device=dev, max_queries=args.max_queries)
            if first is not None:
                break
        if first is not None:
            from torch.profiler import ProfilerActivity, profile

            with torch.inference_mode():
                _ = infer(model, first.batch, args.precision)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                with torch.inference_mode():
                    _ = infer(model, first.batch, args.precision)
                torch.cuda.synchronize()
            table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=35)
            print("\n[torch.profiler] top kernels by CUDA time\n" + table)
            trace = Path(args.out) / f"trace_{args.tag}_S{args.seq_len}.json"
            trace.parent.mkdir(parents=True, exist_ok=True)
            prof.export_chrome_trace(str(trace))
            print(f"[torch.profiler] chrome trace -> {trace}")

    if args.quality:
        qclips = []
        for path in subset:
            # r944: 逐 clip 释放显存，避免碎片累积导致 OOM（质量模式峰值逼近 24GB）
            try:
                import torch as _t
                _t.cuda.empty_cache()
            except Exception:
                pass
            clip = omdata.load_clip(
                path, dataset=args.dataset, t_start=args.t_start, seq_len=args.seq_len,
                device=dev, max_queries=args.max_queries,
            )
            if clip is None:
                continue
            with torch.inference_mode():
                set_query_buf(clip)
                preds = infer(model, clip.batch, args.precision)
            traj = preds["trajectory"][0].float().cpu().numpy()
            # r946: 立即释放大的 GPU 侧预测（trajectory 等），仅保留小张量 camera_pose
            preds = {k: v for k, v in preds.items() if k == "camera_pose"}
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            if args.protocol == "worldtrack":
                if args.wt_queries == "frame0":
                    _, qxy, gt, vis = omwt.frame0_queries(path, clip, t_start=args.t_start)
                    if len(qxy) == 0:
                        continue
                    pt = omwt.sample_frame0_tracks(traj, qxy)
                else:
                    qxy, qt, gt, vis = omwt.official_queries(clip)
                    fill_sparse_map(clip)
                    pt = omdata.sample_tracks(traj, qxy, qt)
                m = omwt.evaluate(pt, gt, vis, align="sim3")
                m["gt_query_reproj_px"] = 0.0
            else:
                c2w = preds["camera_pose"][0].float().cpu().numpy()
                fill_sparse_map(clip)
                pt_world = omdata.sample_tracks(traj, clip.query_xy, clip.query_t)
                _cp = os.environ.get("OMNIX_CORRECT_PATH", "")
                if _cp:
                    pt_world = _apply_corrector(pt_world, clip, _cp)
                pt = ommetrics.world_to_target_camera(pt_world, c2w)
                m = ommetrics.tapvid3d_metrics(pt, clip.gt_tracks, clip.gt_visible, clip.intrinsics)
                m["apd"] = ommetrics.apd_metrics(pt, clip.gt_tracks, clip.gt_visible,
                                                 clip.intrinsics, clip.query_t)["apd16"]
                m["gt_query_reproj_px"] = ommetrics.query_reprojection_error(clip)
            m["clip"] = clip.name
            qclips.append(m)
            extra = " ".join(f"apd{p}={m.get(f'apd{p}', float('nan')):.3f}"
                             for p in sorted(k for k in m if k.startswith("apd") and k[3:].isdigit()))
            _ep = m.get("epe", float("nan"))
            print(f"[quality] {clip.name[:36]:36s} APD={100*m['apd']:6.2f} EPE={_ep:.4f} "
                  f"N={m.get('n_queries', 0):4d} {extra}")
        result["quality_per_clip"] = qclips
        _man = run_manifest(args, cfg)
        # 运行期实际值(hook 记录): 锚帧、target_sel、逐块 memory 长度
        try:
            import sys as _sys
            _md = _sys.modules.get("src.models.model")
            if _md is not None:
                _man["runtime"] = dict(getattr(_md, "_FAST_DIAG", {}) or {})
            _sd = _sys.modules.get("src.models.components.st_module")
            if _sd is not None:
                _d = getattr(_sd, "_ST_DIAG", {}) or {}
                _man["runtime_st"] = {
                    "target_sel": _d.get("target_sel"),
                    "M": _d.get("M"),
                    "blocks": (list(_d.get("blocks", [])) or [])[:16],
                }
        except Exception as _e:
            _man["runtime_error"] = repr(_e)
        result["manifest"] = _man
        if qclips:
            result["quality"] = (omwt.summarize(qclips) if args.protocol == "worldtrack"
                                 else ommetrics.summarize_tapvid3d(qclips))
            q = result["quality"]
            # tapvid3d 的 summarize 只汇总官方指标; 这里补上 APD/EPE 的均值便于跨协议对照
            if "apd_mean" not in q:
                import numpy as _np
                q["apd_mean"] = float(_np.mean([c["apd"] for c in qclips]))
                q["epe_mean"] = float(_np.mean([c.get("epe", float("nan")) for c in qclips]))
                q.setdefault("n_clips", len(qclips))
                q.setdefault("total_queries", int(sum(c.get("n_queries", 0) for c in qclips)))
            print(f"[quality] MEAN({args.protocol}) APD={100*q.get('apd_mean', float('nan')):.2f} "
                  f"EPE={q.get('epe_mean', float('nan')):.4f} clips={q.get('n_clips')} "
                  f"queries={q.get('total_queries')} "
                  f"delta_avg={q.get('average_pts_within_thresh', float('nan')):.4f} "
                  f"jaccard={q.get('average_jaccard', float('nan')):.4f}")

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    outfile = outdir / f"{args.tag}_{args.dataset}_S{args.seq_len}_{stamp}.json"
    outfile.write_text(json.dumps(result, indent=2, default=str))
    print(f"[bench] wrote {outfile}")

    if timer:
        prof = per_clip[-1].get("profile", {}) if per_clip else {}
        if prof:
            print("\n[profile] exclusive GPU time (last clip)")
            tot = sum(v["ms"] for v in prof.values())
            for k, v in sorted(prof.items(), key=lambda kv: -kv[1]["ms"]):
                if v["ms"] < 0.5 and not k.startswith("net."):
                    continue
                print(f"  {k:40s} {v['ms']:9.2f} ms  {100*v['ms']/max(tot,1e-9):5.1f}%  calls={v['calls']}")
            print(f"  {'TOTAL(profiled)':40s} {tot:9.2f} ms")


if __name__ == "__main__":
    main()
