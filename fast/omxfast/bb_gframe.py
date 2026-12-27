"""OMNIX_BB_GFRAME_SUB：global 注意力只读固定 R 个 key 帧（所有 query 共享）。
   恒等检查：R>=16 时必须与原实现逐位一致（用 SDPA 路径验证为 0.000e+00，见 C2.0w）。"""
import math
import os
import torch
import torch.nn.functional as F

_INSTALLED = {}


def install(model, R):
    """在所有 global block 的 attn 上装 patch。返回 undo 函数。"""
    R = int(R)
    if R <= 0:
        return lambda: None
    bb = model.net.backbone
    alt = getattr(bb.pretrained, "alt_start", -1)
    blocks = bb.pretrained.blocks
    gal = [i for i in range(len(blocks)) if alt != -1 and i >= alt and i % 2 == 1]
    saved = {}
    for i in gal:
        mod = blocks[i].attn
        if i in _INSTALLED:
            continue
        saved[i] = mod.forward

        def mk(mod_):
            def fwd(x, pos=None, attn_mask=None):
                if attn_mask is not None or x.dim() != 3:
                    return saved_orig(x, pos=pos, attn_mask=attn_mask)
                b, M, C = x.shape
                if M % 16 != 0:
                    return saved_orig(x, pos=pos, attn_mask=attn_mask)
                Ntok = M // 16
                nh = mod_.num_heads
                hd = C // nh
                qkv = mod_.qkv(x).reshape(b, M, 3, nh, hd).permute(2, 0, 3, 1, 4)
                q, k, v = qkv[0], qkv[1], qkv[2]
                q, k = mod_.q_norm(q), mod_.k_norm(k)
                if mod_.rope is not None and pos is not None:
                    q = mod_.rope(q, pos)
                    k = mod_.rope(k, pos)
                if R >= 16:
                    kg, vg = k, v
                else:
                    if os.environ.get("OMNIX_BB_GFRAME_VIEW", "1") == "1":
                        # 零拷贝：连续切片（视图）
                        st = max(0, min(15 - R + 1, int(os.environ.get("OMNIX_BB_GFRAME_START", "0") or 0)))
                        kg = k.reshape(b, nh, 16, Ntok, hd)[:, :, st:st + R].reshape(b, nh, R * Ntok, hd)
                        vg = v.reshape(b, nh, 16, Ntok, hd)[:, :, st:st + R].reshape(b, nh, R * Ntok, hd)
                    else:
                        idx = torch.linspace(0, 15, R).round().long().to(k.device)
                        kg = k.reshape(b, nh, 16, Ntok, hd)[:, :, idx].reshape(b, nh, R * Ntok, hd)
                        vg = v.reshape(b, nh, 16, Ntok, hd)[:, :, idx].reshape(b, nh, R * Ntok, hd)
                try:
                    from src.models.components.layers.attention import flash_attn_fuc_v3
                    qq = q.transpose(1, 2) if q.is_contiguous() else q.transpose(1, 2).contiguous()
                    kk = kg.transpose(1, 2) if kg.is_contiguous() else kg.transpose(1, 2).contiguous()
                    vv = vg.transpose(1, 2) if vg.is_contiguous() else vg.transpose(1, 2).contiguous()
                    o = flash_attn_fuc_v3(qq, kk, vv, attn_mask=None)
                    o = o.transpose(1, 2) if o.is_contiguous() else o.transpose(1, 2).contiguous()
                except Exception:
                    o = F.scaled_dot_product_attention(q, kg, vg, dropout_p=0.0, is_causal=False)
                    o = o.transpose(1, 2)
                return mod_.proj(o.reshape(b, M, C))

            def saved_orig(x, pos=None, attn_mask=None):
                return saved[i](x, pos=pos, attn_mask=attn_mask)

            return fwd

        mod.forward = mk(mod)
        _INSTALLED[i] = True

    def undo():
        for i, f in saved.items():
            blocks[i].attn.forward = f
            _INSTALLED.pop(i, None)

    return undo


def install_from_env(model):
    R = int(os.environ.get("OMNIX_BB_GFRAME_SUB", "0") or 0)
    if R > 0:
        print(f"[bb-gframe] global 只读 {R}/16 帧 key", flush=True)
        return install(model, R)
    return lambda: None
