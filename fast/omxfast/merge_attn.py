"""backbone global 块的 token 合并(推理期, FastVGGT 式但针对 OmniX 4D 输入)。

OmniX backbone 是 DINOv2 风格 ViT, 交替 local/global。global 块输入 [b, s, n, c]
(s=16 帧, n=721 token/帧 = 1 CLS + 720 patch), 由 process_attention 铺平为
[b, s*n, c] 做全注意力(backbone 的主要开销)。本模块替换 process_attention 的
global 分支: 进入 block 前把每帧 720 patch 按相邻配对合并到 n_keep 个 token,
block 跑完后 unmerge 回 720, 布局与付出完全一致。

用法(环境变量):
  OMNIX_BB_MERGE=360    每帧保留 patch 数 (720->360); 0=关闭
  OMNIX_BB_MERGE_LAYERS=13,15,...  指定 global 块; 默认全部 global 块
"""

from __future__ import annotations

import os

import torch


def parse_layers(s: str | None, alt_start: int, n_block: int) -> set[int]:
    if s is None or str(s).strip() in ("", "all"):
        return {i for i in range(n_block) if alt_start != -1 and i >= alt_start and i % 2 == 1}
    out = set()
    for tok in str(s).split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok.startswith("L"):
            lo = int(tok[1:])
            out |= {i for i in range(lo, n_block) if i % 2 == 1}
        else:
            out.add(int(tok))
    return out


def patch_backbone_global_merge(backbone, n_keep: int, layers: str | None):
    residual_mode = os.environ.get("OMNIX_BB_MERGE_RESIDUAL", "0") == "1"
    alt_start = getattr(backbone, "alt_start", -1)
    n_block = len(backbone.blocks)
    merge_layers = parse_layers(layers, alt_start, n_block)
    per = 721                       # 1 CLS + 720 patch (每帧)
    for i, blk in enumerate(backbone.blocks):
        blk._omx_idx = i

    orig_pa = backbone.process_attention

    def patched_global(self, x, block, attn_type="global", pos=None, attn_mask=None):
        # 进入时 x 是 4 维 [b, s, n, c] (depth_anything 的 process_attention 接口)
        if x.dim() != 4:
            return orig_pa(x, block, attn_type=attn_type, pos=pos, attn_mask=attn_mask)
        b, s, n, c = x.shape
        if attn_type != "global":
            return orig_pa(x, block, attn_type=attn_type, pos=pos, attn_mask=attn_mask)
        blk_i = getattr(block, "_omx_idx", -1)
        if blk_i not in merge_layers:
            return orig_pa(x, block, attn_type=attn_type, pos=pos, attn_mask=attn_mask)
        if n != per:
            raise RuntimeError(f"blk {blk_i}: 期望每帧 {per} token, 实际 {n}")
        BS = b * s
        xg = x.reshape(BS, per, c)                # [BS, 721, c]
        # CLS 在 token 轴(dim1)第 0 个
        cls, patch = xg[:, :1, :], xg[:, 1:, :]   # [BS,1,c], [BS,720,c]
        n_out = n_keep                            # 720 -> n_keep
        n_pair = n_pairs(720, n_out)
        group = patch[:, : 2 * n_pair].reshape(BS, n_pair, 2, c)
        pm = group.mean(2)                        # [BS, n_pair, c]
        unused = patch[:, 2 * n_pair:]            # 未配对的直接保留
        xm_patch = torch.cat([pm, unused], dim=1) # [BS, n_pair + (720-2*n_pair), c]
        assert xm_patch.shape[1] == n_out, f"blk{blk_i}: 合并后 {xm_patch.shape[1]} != {n_out}"
        xm = torch.cat([cls, xm_patch], dim=1)    # [BS, 1+n_out, c]
        ppm = None
        if pos is not None:
            pg = pos.reshape(BS, per, pos.shape[-1])
            p_cls, p_patch = pg[:, :1, :], pg[:, 1:, :]
            p_m = p_patch[:, : 2 * n_pair].reshape(BS, n_pair, 2, pos.shape[-1])[:, :, 0]
            p_unused = p_patch[:, 2 * n_pair:]
            p_pm = torch.cat([p_m, p_unused], dim=1)
            ppm = torch.cat([p_cls, p_pm], dim=1) # [BS, 1+n_out, d]
        xm = xm.reshape(b, s * (1 + n_out), c)
        ppm = ppm.reshape(b, s * (1 + n_out), pos.shape[-1]) if ppm is not None else None
        out = block(xm, pos=ppm, attn_mask=attn_mask)   # [b, s*(1+n_out), c]
        out_r = out.reshape(BS, 1 + n_out, c)
        xm_r = xm.reshape(BS, 1 + n_out, c)
        if residual_mode:
            # 残差保持型: 只在粗网格上取"更新量" B(DX)-DX, 细粒度状态 X 原样保留
            out_r = out_r - xm_r
        cls_o, patch_o = out_r[:, :1, :], out_r[:, 1:, :]
        pm_o = patch_o[:, :n_pair]
        unused_o = patch_o[:, n_pair:]
        pu = pm_o.unsqueeze(2).expand(BS, n_pair, 2, c).reshape(BS, 2 * n_pair, c)
        full_patch = torch.cat([pu, unused_o], dim=1)    # [BS, 720, c]
        upd = torch.cat([cls_o, full_patch], dim=1)      # [BS, 721, c]
        if residual_mode:
            upd = x.reshape(BS, per, c) + upd            # B~(X) = X + U[B(DX)-DX]
        return upd.reshape(b, s, per, c)

    backbone.process_attention = patched_global.__get__(backbone)


def n_pairs(n, n_keep):
    """把 n 个 token 合并到 n_keep 保留时, 需合并的配对对数(多余的直接保留)。"""
    return (n - n_keep)  # 每合一对少一个 token


def apply_global_merge(bb=None):
    n_keep = os.environ.get("OMNIX_BB_MERGE", "0")
    layers = os.environ.get("OMNIX_BB_MERGE_LAYERS", None)
    nk = int(n_keep)
    if nk > 0 and bb is not None:
        patch_backbone_global_merge(bb, nk, layers)
        _res = "residual" if os.environ.get("OMNIX_BB_MERGE_RESIDUAL", "0") == "1" else "plain"
        print(f"[merge] backbone global merge: 720->{nk}, layers={layers}, mode={_res}", flush=True)


class _IdentityBlock(torch.nn.Module):
    """把 backbone 深层 block 替换为恒等, 用于"深度冗余"探针(层跳过)。"""
    def __init__(self):
        super().__init__()

    def forward(self, x, pos=None, attn_mask=None):
        return x


class _ZeroOutFFN(torch.nn.Module):
    """输出恒为 0 的占位模块, 用于**真正删除** FFN 残差支路。

    公开 block 的计算是 `x <- x + LayerScale(MLP(LN(x)))`。
    若把 `mlp` 换成 `nn.Identity`, 残差会变成 `x + LayerScale(LN(x))` —— 那是**新增一项**,
    不是删除(见 GPT/10-19.md §1.2)。换成零输出后, 该支路严格为 0, 才是真删。
    """

    def forward(self, *args, **kwargs):
        return 0.0


class _ResidualCorrector(torch.nn.Module):
    """零初始化残差特征校正器: x -> x + net(x), 末层零初始化 => 起点严格恒等。"""

    def __init__(self, dim: int = 3072, hidden: int = 64):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(dim, hidden),
            torch.nn.GELU(),
            torch.nn.Linear(hidden, dim),
        )
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        dt = x.dtype
        y = x.float()
        return (y + self.net(y)).to(dt)


class _FirstOrderFFN(torch.nn.Module):
    """共运动分组的一阶响应 FFN 共享(方向 2)。

    对同一 patch 位置跨帧的 token 组(输入形状 [b*im, 721, C], dim0 即帧轴):
        F(z_i) ≈ F(c) + a_i · (J_F(c) v),   a_i = <z_i − c, v>
    其中 c = 组均值, v = 组内最大偏离方向(r=1), J_F(c)v 用**有限差分**得到
    (一次额外前向, 不依赖 MLP 内部结构, 也不用 autograd 求 Jacobian)。

    成本: 每组 gs 个 token 只需 2 次 FFN 前向 => 约 2/gs 的 FFN 计算。
    """
    def __init__(self, orig, group_size=8, eps_scale=1.0, central=False, vmode="max"):
        super().__init__()
        self.orig = orig
        self.gs = int(group_size)
        self.scale = float(eps_scale)
        self.central = bool(central)
        self.vmode = vmode

    def forward(self, x):
        gs = self.gs
        if x.dim() != 3 or gs <= 1:
            return self.orig(x)
        N = x.shape[0]
        if N % gs != 0:
            # 自适应: 取不超过 gs 的最大因子(避免整段回退成 op 无效)
            gs = max([d for d in range(1, min(gs, N) + 1) if N % d == 0] or [1])
            if gs <= 1:
                return self.orig(x)
        T, C = x.shape[1], x.shape[2]
        G = N // gs
        xr = x.reshape(G, gs, T, C)
        c = xr.mean(1)                                   # [G,T,C]
        if self.vmode == "first":
            # 便宜的方向: 用第 0 帧相对均值的偏差(避免 norm/argmax/gather 那几趟大张量)
            v = xr[:, 0] - c
            eps_ref = v.norm(dim=-1, keepdim=True)
        else:
            d = xr - c[:, None]
            nrm = d.norm(dim=-1)
            idx = nrm.argmax(1)[:, None, :, None].expand(-1, 1, T, C)
            v = torch.gather(d, 1, idx).squeeze(1)
            eps_ref = nrm.amax(1).unsqueeze(-1)
        vn = v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        v = v / vn
        eps = (self.scale * eps_ref).clamp_min(1e-6)     # [G,T,1]
        # 步长下界: 组内偏差很小时, 有限差分会被相消误差吃掉
        floor = 1e-2 * c.norm(dim=-1, keepdim=True)
        eps = torch.maximum(eps, floor)
        Fc = self.orig(c)
        if self.vmode == "none":
            # 零阶: 只广播组均值的 FFN 更新(无 v / 无差分 / 无逐 token 修正)
            return Fc[:, None].expand(G, gs, T, C).reshape(N, T, C)
        if self.central:
            Jv = (self.orig(c + eps * v) - self.orig(c - eps * v)) / (2.0 * eps)
        else:
            Jv = (self.orig(c + eps * v) - Fc) / eps

        a = ((xr - c[:, None]) * v[:, None]).sum(-1, keepdim=True)   # [G,gs,T,1]
        out = Fc[:, None] + a * Jv[:, None]
        return out.reshape(N, T, C)


def apply_ffn_first_order(bb=None, spec=None):
    """spec: "起始层:组大小[:eps_scale]", 例如 "27:8"。"""
    import os as _os
    if spec is None:
        spec = _os.environ.get("OMNIX_FFN_FO", "")
    if not spec or bb is None:
        return bb
    parts = str(spec).split(":")
    st = int(parts[0])
    gs = int(parts[1]) if len(parts) > 1 else 8
    sc = float(parts[2]) if len(parts) > 2 else 1.0
    central = len(parts) > 3 and parts[3] == "c"
    vmode = parts[4] if len(parts) > 4 else "max"
    blocks = getattr(bb, "blocks", None)
    hit = 0
    for i in range(st, len(blocks)):
        b = blocks[i]
        for name in ("mlp", "ffn", "mlp_layer", "ffn_layer"):
            sub = getattr(b, name, None)
            if sub is not None and not isinstance(sub, _FirstOrderFFN):
                setattr(b, name, _FirstOrderFFN(sub, gs, sc, central, vmode))
                hit += 1
                break
    print(f"[ffn-fo] blocks[{st}:{len(blocks)}] 一阶响应共享: gs={gs} eps_scale={sc} central={central} vmode={vmode} 命中 {hit}",
          flush=True)
    return bb


def apply_backbone_mlp_prune(bb=None, start_at=None):
    """细粒度剪枝: 把 block[start_at:] 的 FFN(mlp) 换成零输出, 保留注意力。

    比"整层跳过"更细的粒度。来自 OMNIX_BB_MLP_PRUNE=<起始层下标>。
    """
    import os as _os
    if start_at is None:
        start_at = _os.environ.get("OMNIX_BB_MLP_PRUNE", "")
    if not start_at or bb is None:
        return bb
    st = int(start_at)
    blocks = getattr(bb, "blocks", None)
    if blocks is None:
        return bb
    hit, names = 0, set()
    for i in range(st, len(blocks)):
        b = blocks[i]
        for name in ("mlp", "ffn", "mlp_layer", "ffn_layer"):
            sub = getattr(b, name, None)
            if sub is not None and not isinstance(sub, _ZeroOutFFN):
                setattr(b, name, _ZeroOutFFN())
                names.add(name)
                hit += 1
                break
    print(f"[mlp-prune] FFN 置零(真删残差): blocks[{st}:{len(blocks)}], 命中 {hit} 个, 名称={sorted(names)}",
          flush=True)
    return bb


def apply_backbone_depth_prune(bb=None, stop_at=None):
    """把 backbone.blocks[stop_at:] 替换为恒等(推理期层剪枝探针)。
    stop_at 来自 OMNIX_BB_STOP_AT。替换后 blocks_to_take 逻辑不变(循环照走,block 恒等)。
    """
    if stop_at is None:
        stop_at = int(os.environ.get("OMNIX_BB_STOP_AT", "0") or 0)
    if stop_at <= 0 or bb is None or stop_at >= len(bb.blocks):
        return bb
    n_replaced = 0
    for i in range(stop_at, len(bb.blocks)):
        if not isinstance(bb.blocks[i], _IdentityBlock):
            bb.blocks[i] = _IdentityBlock()
            n_replaced += 1
    print(f"[prune] backbone 深度剪枝: 替换 {stop_at}..38 共 {n_replaced} 层为恒等", flush=True)
    return bb



class _TrainedProj(torch.nn.Module):
    """训练好的 3 层 MLP 投影: 把剪枝后深层 patch 特征投影回接近完整深层特征。"""
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(dim, hidden), torch.nn.SiLU(),
            torch.nn.Linear(hidden, hidden), torch.nn.SiLU(),
            torch.nn.Linear(hidden, dim),
        )

    def forward(self, x):
        return self.net(x)


def _load_one_proj(ckpt, bb):
    if ckpt is None or not ckpt or bb is None:
        return None
    from pathlib import Path as _P
    if not _P(ckpt).exists():
        print(f"[distill] 投影权重不存在: {ckpt}", flush=True)
        return None
    sd = torch.load(ckpt, map_location="cpu")
    dim = sd["net.0.weight"].shape[1]
    hidden = sd["net.0.weight"].shape[0]
    proj = _TrainedProj(dim, hidden)
    proj.load_state_dict(sd)
    proj = proj.to(next(bb.parameters()).device).eval()
    return proj


def load_distill_proj(bb=None, ckpt=None, idx_json=None):
    """加载两级投影(或单级)挂到 backbone._distill_proj_L2/_L3。"""
    import os as _os
    from pathlib import Path as _P
    if ckpt is None:
        ckpt = _os.environ.get("OMNIX_DISTILL_CKPT", "")
    if not ckpt or bb is None:
        return bb
    if ckpt.endswith(".pt"):
        _p = _load_one_proj(ckpt, bb)
        if _p is not None:
            bb._distill_proj_L3 = _p
            print(f"[distill] 已挂载单级投影 L3 @ {ckpt}", flush=True)
        return bb
    # json index 或目录
    ip = _P(ckpt) if str(ckpt).endswith(".json") else (_P(ckpt) / "distill_proj_index.json")
    if ip.exists():
        import json as _json
        try:
            idx = _json.loads(ip.read_text())
            lv = idx.get("levels", idx) if isinstance(idx, dict) else idx
        except Exception:
            lv = {}
        for li in ("2", "3"):
            fk = (lv.get(li) if isinstance(lv, dict) else None) if lv else None
            if fk:
                _p = _load_one_proj(fk, bb)
                if _p is not None:
                    setattr(bb, f"_distill_proj_L{li}", _p)
        print(f"[distill] 已挂载两级投影 @ {ip}", flush=True)
    else:
        print(f"[distill] 找不到投影 index: {ip}", flush=True)
    return bb
