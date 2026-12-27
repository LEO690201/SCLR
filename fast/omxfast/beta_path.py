"""β 路径的推理期集成: 用 28 通道响应系数取代整套可变形采样。

接入方式:
    from omxfast.beta_path import install
    install(model, ckpt_path)      # 之后 model(...) 就走 β 路径

原理: y = a·V_s = β·Bᵀ, rank(V_s) <= 3*9+1 = 28 (A1-M3)。
  1. 小头在 coarse 网格上预测 β (28 通道), 输入 = 深度 patch 特征 + pts3d + 动态分
     + 完整 ST 运动字典(4 level x 9 通道);
  2. 双线性上采样到像素分辨率;
  3. trajectory 侧 y = β·B (B 由该 clip 的 V_s 通过 VᵀV 特征分解现算)。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from einops import rearrange

RANK = 28


class BetaHead(torch.nn.Module):
    def __init__(self, cin, hidden=192, rank=RANK):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(cin, hidden, 1), torch.nn.GELU(),
            torch.nn.Conv2d(hidden, hidden, 3, padding=1), torch.nn.GELU(),
            torch.nn.Conv2d(hidden, hidden, 3, padding=1), torch.nn.GELU(),
            torch.nn.Conv2d(hidden, rank, 1),
        )

    def forward(self, x):
        return self.net(x)


class _StubOffset(torch.nn.Module):
    """β/γ 路径下 offset 头不再需要: 只提供 trajectory 会切片的最小键。"""
    pred_conf = False

    def __init__(self, nlev=4, num_point=9):
        super().__init__()
        self.nlev, self.np_ = nlev, num_point

    def forward(self, feats, H, W, *a, **kw):
        # feats[0] 是 (patch, cls, ...) 元组; patch 形状 [b, im, n, c]
        try:
            t0 = feats[0]
            while isinstance(t0, (tuple, list)):
                t0 = t0[0]
            b, im = int(t0.shape[0]), int(t0.shape[1])
        except Exception:
            b, im = 1, 1
        z = lambda *sh: torch.zeros(*sh, device=feats[0][0].device
                                    if torch.is_tensor(feats[0][0]) else "cuda",
                                    dtype=torch.float32)
        return {"sampling_weights": z(b, im, H, W, self.nlev * self.np_),
                "sampling_offsets": z(b, im, H, W, self.nlev * self.np_ * 2)}


def _as_t(x):
    """把可能的 (tensor, ...) 元组取成单个 tensor。"""
    while isinstance(x, (tuple, list)):
        if len(x) == 0:
            raise RuntimeError("empty tuple in beta input")
        x = x[0]
    return x


def _build_X_gamma(feats_deep, pts, mfl, dyn, grid, sel, M):
    feats_deep = _as_t(feats_deep); pts = _as_t(pts); dyn = _as_t(dyn)
    b, im, h, w, _ = pts.shape
    hp, wp = grid, max(8, int(round(grid * w / h)))
    fts = feats_deep.float().reshape(b * im, -1, 36, 20)
    feat_g = F.adaptive_avg_pool2d(fts, (hp, wp)).reshape(b, im, -1, hp, wp)
    pts_g = F.adaptive_avg_pool2d(pts.float().permute(0, 1, 4, 2, 3).reshape(b * im, 3, h, w),
                                  (hp, wp)).reshape(b, im, 3, hp, wp)
    dyn_g = F.adaptive_avg_pool2d(dyn.float().reshape(b * im, 1, 36, 20),
                                  (hp, wp)).reshape(b, im, 1, hp, wp)
    mg = []
    for f in mfl:
        bb, im__, t_, n_, c_ = f.shape
        xa = f.index_select(2, sel.to(f.device)).reshape(bb * im__, M * c_, n_)
        xa = F.adaptive_avg_pool1d(xa, hp * wp)
        mg.append(xa.reshape(bb, im__, M * c_, hp, wp))
    return torch.cat([feat_g, pts_g, dyn_g, torch.cat(mg, 2)], 2), hp, wp


def _build_X(feats_deep, pts, mfl, dyn, grid):
    """按训练脚本完全相同的方式构造输入。"""
    feats_deep = _as_t(feats_deep)
    pts = _as_t(pts)
    dyn = _as_t(dyn)
    b, im, h, w, _ = pts.shape
    hp, wp = grid, max(8, int(round(grid * w / h)))
    fts = feats_deep.float().reshape(b * im, -1, 36, 20)
    feat_g = F.adaptive_avg_pool2d(fts, (hp, wp)).reshape(b, im, -1, hp, wp)
    pts_g = F.adaptive_avg_pool2d(pts.float().permute(0, 1, 4, 2, 3).reshape(b * im, 3, h, w),
                                  (hp, wp)).reshape(b, im, 3, hp, wp)
    dyn_g = F.adaptive_avg_pool2d(dyn.float().reshape(b * im, 1, 36, 20),
                                  (hp, wp)).reshape(b, im, 1, hp, wp)
    mg = []
    for f in mfl:
        bb, im_, t_, n_, c_ = f.shape
        hp_ = int(round((n_ * 1.8) ** 0.5)); wp_ = n_ // hp_
        x = rearrange(f, "b im t (hp wp) c -> b im hp wp (t c)", hp=hp_, wp=wp_)
        x = x.permute(0, 1, 4, 2, 3).reshape(bb * im_, -1, hp_, wp_)
        x = F.adaptive_avg_pool2d(x.float(), (hp, wp)).reshape(bb, im_, -1, hp, wp)
        mg.append(x)
    motion = torch.cat(mg, 2)[..., : 9 * len(mg), :, :]
    return torch.cat([feat_g, pts_g, dyn_g, motion], 2), hp, wp


def _basis(V, rank=RANK):
    C = V.T @ V
    w, U = torch.linalg.eigh(C)
    idx = torch.argsort(w, descending=True)[:rank]
    return U[:, idx].T.contiguous().float()


def _build_V(mfl, dyn):
    rows = []
    for f in mfl:
        bb, im_, t_, n_, c_ = f.shape
        hp_ = int(round((n_ * 1.8) ** 0.5)); wp_ = n_ // hp_
        x = rearrange(f, "b im t (hp wp) c -> b im hp wp (t c)", hp=hp_, wp=wp_)
        d = dyn
        while d.dim() > 3:
            d = d.squeeze(0) if d.shape[0] == 1 else d.reshape(d.shape[0], d.shape[1], -1)
        d = d.reshape(bb, im_, hp_, wp_)
        x = torch.cat([x, d.unsqueeze(-1)], dim=-1)
        rows.append(x.reshape(-1, x.shape[-1]).double())
    return torch.cat(rows, 0)


def _interp_W(T, M, device, dtype=torch.float32):
    import math as _m
    t = torch.arange(T, device=device, dtype=torch.float64)[:, None]
    m = torch.arange(M, device=device, dtype=torch.float64)[None, :]
    phi = torch.cos(_m.pi * (t + 0.5) * m / T) * _m.sqrt(2.0 / T)
    phi[:, 0] = 1.0 / _m.sqrt(T)
    sel = torch.linspace(0, T - 1, M).round().long()
    W = phi @ torch.linalg.inv(phi[sel])
    return W.to(dtype), sel


def install(model, ckpt, grid=65, verbose=True, mode="beta"):
    dev = next(model.parameters()).device
    sd = torch.load(ckpt, map_location=dev)
    cin = sd["cin"] if "cin" in sd else 3112
    head = BetaHead(cin, sd.get("hidden", 192), sd.get("rank", RANK)).to(dev)
    _h = sd["head"]
    if not any(k.startswith("net.") for k in _h):        # 训练侧存的是纯 Sequential
        _h = {"net." + k: v for k, v in _h.items()}
    head.load_state_dict(_h); head.eval()

    tm = model.net.trajectory_mod
    traj_mod = sys.modules[type(tm).__module__]
    bbk = model.net.backbone
    st = {}

    ob = bbk.forward

    def capbb(x, **kw):
        out = ob(x, **kw)
        _o = out
        while isinstance(_o, (tuple, list)):
            _o = _o[0]
        if isinstance(_o, (tuple, list)):
            _o = _o[-1]
        st["feats"] = _o
        return out
    bbk.forward = capbb

    otm = tm.forward

    def beta_tm(pts3d, offset_output, motion_field_list=None, dynamic_token_info=None, time_info=None):
        with torch.no_grad():
            feats_deep = _as_t(st["feats"])
            dyn = _as_t(dynamic_token_info["dynamic_score"])
            pts3d_t = _as_t(pts3d)
            M = sd.get("M", 3)
            T = (9 * 0 + 0)
            b_, im_, Hh, Ww, _ = pts3d_t.shape
            Tf = int(motion_field_list[0].shape[2])
            Wm, sel = _interp_W(Tf, M, pts3d.device)
            if mode == "gamma":
                X, hp, wp = _build_X_gamma(feats_deep, pts3d_t.float(), motion_field_list, dyn,
                                           grid, sel, M)
            else:
                X, hp, wp = _build_X(feats_deep, pts3d_t.float(), motion_field_list, dyn, grid)
            b2, im2, C_, _, _ = X.shape
            out = head(X.reshape(b2 * im2, C_, hp, wp)).reshape(b2, im2, RANK, hp, wp)
            out = F.interpolate(out.reshape(b2 * im2, RANK, hp, wp), size=(Hh, Ww),
                                mode="bilinear", align_corners=False)
            out = out.reshape(b2, im2, RANK, Hh, Ww).permute(0, 1, 3, 4, 2).float()
            if mode == "gamma":
                gam = out[..., : RANK - 1].reshape(b2, im2, Hh, Ww, M, 9)
                ym = torch.einsum("tm,bihwmc->bihwtc", Wm, gam).reshape(b2, im2, Hh, Ww, Tf * 9)
                y = torch.cat([ym, out[..., RANK - 1:]], -1)
                traj_mod._BETA_BUF["y"] = y
                traj_mod._BETA_BUF.pop("beta", None)
            else:
                V = _build_V(motion_field_list, dyn)
                traj_mod._BETA_BUF["beta"] = out
                traj_mod._BETA_BUF["B"] = _basis(V)
            traj_mod._BETA_BUF["quiet"] = 1
        return otm(pts3d, offset_output, motion_field_list=motion_field_list,
                   dynamic_token_info=dynamic_token_info, time_info=time_info)
    tm.forward = beta_tm
    model.net.offset_head = _StubOffset().to(dev)
    if verbose:
        print(f"[beta-path] 已启用: ckpt={Path(ckpt).name} grid={grid} "
              f"params={sum(p.numel() for p in head.parameters())/1e3:.0f}k", flush=True)
    return model
