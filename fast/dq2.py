"""dq2: 关键修正 —— 所有 OMNIX_* 环境变量在 **任何 omxfast 导入之前** 设置。
DQ_MODE=ref => 清空全部压缩开关(真发布路径); DQ_MODE=stu => 全部开启(压缩路径)
"""
import os, sys

ALL_SW = ("OMNIX_ST_MEM_STRIDE", "OMNIX_OFFSET_FRAME_ADAPT", "OMNIX_OFFSET_FRAME_RANK",
          "OMNIX_ST_TARGET_RANK", "OMNIX_ST_TOPK", "OMNIX_MSDA_FRAME_CHUNK",
          "OMNIX_TRAJ_MATRIX_FREE", "OMNIX_TRAJ_QUERY_ONLY", "OMNIX_OFFSET_SHARED")
MODE = os.environ.get("DQ_MODE", "ref")
if MODE == "ref":
    for k in ALL_SW: os.environ.pop(k, None)
    print("[dq2] MODE=ref  -> %s" % {k: os.environ.get(k) for k in ALL_SW}, flush=True)
else:
    _DROP = set(x.strip() for x in os.environ.get("DQ_DROP", "").split(",") if x.strip())
    if "OMNIX_OFFSET_FRAME_ADAPT" not in _DROP: os.environ["OMNIX_OFFSET_FRAME_ADAPT"] = os.environ.get("DQ_OFA", "1")
    # r17ff: **调用方显式设置的环境变量优先**，不再被 DQ_OFR 默认值覆盖。
    # 之前这里无条件写 24，导致所有"FINAL 配置"的质量评测实际跑的是 OFR=24 而不是 FINAL 的 OFR=1。
    if "OMNIX_OFFSET_FRAME_RANK" not in _DROP:
        if "OMNIX_OFFSET_FRAME_RANK" in os.environ:
            if os.environ.get("DQ_OFR") and os.environ["DQ_OFR"] != os.environ["OMNIX_OFFSET_FRAME_RANK"]:
                print("[dq2] !! OFR 冲突: 环境=%s 但 DQ_OFR=%s => 保留环境值"
                      % (os.environ["OMNIX_OFFSET_FRAME_RANK"], os.environ["DQ_OFR"]), flush=True)
        else:
            os.environ["OMNIX_OFFSET_FRAME_RANK"] = os.environ.get("DQ_OFR", "24")
    # r17gi: DQ_LOO=<switch> 表示"留一法去掉这一项" => 直接并入 DQ_DROP（会被跳过设置并被 pop）
    _LOO = (os.environ.get("DQ_LOO", "") or "").strip()
    if _LOO:
        _DROP = set(_DROP) | {_LOO}
        print("[dq2] LOO: 去掉 %s" % _LOO, flush=True)
    if "OMNIX_ST_TARGET_RANK" not in _DROP:
        if os.environ.get("DQ_RANK"):
            os.environ["OMNIX_ST_TARGET_RANK"] = os.environ["DQ_RANK"]
        elif os.environ.get("OMNIX_ST_TARGET_RANK"):
            pass          # 调用方显式值优先（r17gi）
        else:
            os.environ["OMNIX_ST_TARGET_RANK"] = "8"
    if "OMNIX_ST_MEM_STRIDE" not in _DROP and not os.environ.get("OMNIX_ST_MEM_STRIDE"):
        os.environ["OMNIX_ST_MEM_STRIDE"] = os.environ.get("DQ_STRIDE", "64")
    if "OMNIX_ST_TOPK" not in _DROP: os.environ["OMNIX_ST_TOPK"] = os.environ.get("DQ_TOPK", "0.12")
    if "OMNIX_MSDA_FRAME_CHUNK" not in _DROP: os.environ["OMNIX_MSDA_FRAME_CHUNK"] = "1"
    if "OMNIX_TRAJ_MATRIX_FREE" not in _DROP: os.environ["OMNIX_TRAJ_MATRIX_FREE"] = "1"
    if "OMNIX_TRAJ_QUERY_ONLY" not in _DROP and not os.environ.get("OMNIX_TRAJ_QUERY_ONLY"):
        os.environ["OMNIX_TRAJ_QUERY_ONLY"] = "1"
    if "OMNIX_OFFSET_SHARED" not in _DROP: os.environ["OMNIX_OFFSET_SHARED"] = "1"
    for _k in [x.strip() for x in os.environ.get("DQ_DROP","").split(",") if x.strip()]:
        os.environ.pop(_k, None)
    print("[dq2] MODE=stu  -> %s" % {k: os.environ.get(k) for k in ALL_SW}, flush=True)
    _FULL = ("OMNIX_TRAJ_COEF_RANK", "OMNIX_TRAJ_COEF_CHUNK", "OMNIX_OFFSET_FRAME_RANK",
             "OMNIX_OFFSET_BF16", "OMNIX_ST_BF16", "OMNIX_TRAJ_QUERY_ONLY",
             "OMNIX_ST_MEM_STRIDE", "OMNIX_ST_TARGET_RANK", "OMNIX_COEF_W_MODE", "OMNIX_COEF_W_SMOOTH")
    print("[dq2] FULL cfg -> %s" % {k: os.environ.get(k) for k in _FULL}, flush=True)

sys.path.insert(0, "fast")
import numpy as np, torch
from tdiag import sample_tracks_t as _st_t, make_col as _mkc


def main():
    import omxfast.model as M, omxfast.data as omdata, omxfast.metrics as OMM
    from bench import set_query_buf, infer
    dev = torch.device("cuda:0")
    start = int(os.environ.get("DQ_START", "55")); n = int(os.environ.get("DQ_N", "6"))
    S = int(os.environ.get("DQ_SEQ", "48")); MQ = int(os.environ.get("DQ_MQ", "32"))
    root = os.environ["OMNIX_DATA_ROOT"]; ds = os.environ.get("DQ_DS", "drivetrack_candidate100_v3")
    files = omdata.list_clips(root, ds)[start:start + n]
    print("[dq2] clips %d..%d n=%d S=%d MQ=%d" % (start, start + n - 1, len(files), S, MQ), flush=True)

    with M.composed_config() as cfg:
        model = M.build_model(cfg, device=dev)
    model.eval()
    for p in model.net.parameters(): p.requires_grad_(False)

    KEYS = ["average_pts_within_thresh", "average_jaccard", "apd", "pts_within_16"]
    res = {k: [] for k in KEYS}
    _errs = []
    for i, f in enumerate(files):
        c = omdata.load_clip(f, ds, t_start=0, seq_len=S, device=dev, max_queries=MQ)
        if c is None or getattr(c, "batch", None) is None: continue
        set_query_buf(c)
        try:
            with torch.no_grad(): o = infer(model, c.batch, "release")
            qxy = torch.as_tensor(np.asarray(c.query_xy), device=dev, dtype=torch.float32)
            qt = torch.as_tensor(np.asarray(c.query_t), device=dev)
            try:
                if hasattr(omdata, "fill_sparse_map"): omdata.fill_sparse_map(c)
            except Exception: pass
            col = None
            try:
                sm = getattr(omdata, "_SPARSE_MAP", {})
                if sm.get("map") is not None: col = _mkc(qxy, int(sm.get("W", 1)), sm["map"], dev)
            except Exception: pass
            pw = _st_t(o["trajectory"][0].float(), qxy, qt, col)
            cp = o["camera_pose"][0].float()
            pt = torch.einsum("tij,tnj->tni", cp[:, :3, :3].transpose(1, 2), pw - cp[:, :3, 3][:, None, :])
            del o
            torch.cuda.empty_cache()
            m = OMM.tapvid3d_metrics(pt.detach().cpu().numpy(), c.gt_tracks, c.gt_visible,
                                     np.asarray(c.intrinsics), scaling="median")
        except Exception as e:
            _errs.append(i)
            print("[dq2] clip %d ERR %s %s" % (i, type(e).__name__, str(e)[:70]), flush=True)
            if os.environ.get("DQ_TRACEBACK") == "1":
                import traceback as _tb, io as _io
                with _io.open(os.path.expanduser("~/tb_clip%d.txt" % i), "w") as _f:
                    _f.write(_tb.format_exc())  # DQ_TBFILE
            continue
        for k in KEYS: res[k].append(float(m.get(k, np.nan)))
        print("[dq2] %d/%d apd=%.4f" % (i + 1, len(files), res["average_pts_within_thresh"][-1]), flush=True)

    out = os.environ.get("DQ_OUT", "/tmp/out.npz")
    import json as _json
    _meta = {"mode": MODE, "start": start, "n": n, "seq": S, "mq": MQ,
             "switches": {k: os.environ.get(k) for k in ALL_SW},
             "n_saved": len(res[KEYS[0]])}
    _mp = os.environ.get("DQ_META", out + ".meta.json")
    try:
        open(_mp, "w").write(_json.dumps(_meta, indent=1))
        print("[dq2] meta -> %s" % _mp, flush=True)
    except Exception as _e:
        print("[dq2] meta fail", _e, flush=True)
    if _errs:
        print("[dq2] !! %d 个片段失败: %s => 本次结果**不可用**，不写 npz" % (len(_errs), _errs[:10]), flush=True)
        print("DQ2_FAILED", flush=True)
        raise SystemExit(2)
    if len(res[KEYS[0]]) != len(files):
        print("[dq2] !! 片段数不符: 请求 %d, 实际保存 %d (被跳过 %d) => 解读时必须连同 n 一起报"
              % (len(files), len(res[KEYS[0]]), len(files) - len(res[KEYS[0]])), flush=True)
    if len(res[KEYS[0]]) == 0:
        print("[dq2] !! n=0 => 不写 npz", flush=True); print("DQ2_FAILED", flush=True); raise SystemExit(2)
    np.savez(out, **{k: np.array(v) for k, v in res.items()})
    print("[dq2] saved n=%d -> %s" % (len(res[KEYS[0]]), out), flush=True)
    print("DQ2_DONE", flush=True)


if __name__ == "__main__":
    main()
