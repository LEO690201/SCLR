"""r1746: 训练诊断 (11-26.md 实验 A+B+C)
A: 记录初始 loss / 梯度范数 / 参数变化 / 训后 student-vs-teacher 与 student-vs-GT
B: L = L_task + lam*L_teacher + mu*L_preserve  (task 用多阈值软代理, 直接对齐指标)
C: 只训 LoRA (B=0 初始化), 冻结 backbone 与原 ST 主体
"""
import os, glob, time, math
import itertools
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

COMP = dict(OMNIX_ST_MEM_STRIDE="64", OMNIX_OFFSET_FRAME_ADAPT="1", OMNIX_OFFSET_FRAME_RANK="24")
R_LORA = 16
THRESH = {1: 0.01, 2: 0.04, 4: 0.16, 8: 0.64, 16: 2.56}
BETA = 0.25
LAM = float(os.environ.get("TD_LAM", "0.5"))     # teacher consistency
MU  = float(os.environ.get("TD_MU",  "1e-3"))    # preserve
LR  = float(os.environ.get("TD_LR",  "3e-4"))
STEPS = int(os.environ.get("TD_STEPS", "240"))
SEQ, MQ = 24, 96                                  # 训练用 S=24 省显存

def set_comp(on):
    for k in ("OMNIX_ST_MEM_STRIDE", "OMNIX_OFFSET_FRAME_ADAPT", "OMNIX_OFFSET_FRAME_RANK"):
        os.environ.pop(k, None)
    if on:
        for k, v in COMP.items(): os.environ[k] = v

class LoRALinear(nn.Module):
    def __init__(self, base):
        super().__init__(); self.base = base
        for p in base.parameters(): p.requires_grad_(False)
        dv, dt = base.weight.device, base.weight.dtype
        self.A = nn.Parameter(torch.zeros(R_LORA, base.in_features, device=dv, dtype=dt))
        self.B = nn.Parameter(torch.zeros(base.out_features, R_LORA, device=dv, dtype=dt))
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5); nn.init.zeros_(self.B)
        self.scale = 1.0
    @property
    def weight(self): return self.base.weight
    @property
    def bias(self): return self.base.bias
    @property
    def in_features(self): return self.base.in_features
    @property
    def out_features(self): return self.base.out_features
    def forward(self, x):
        y = self.base(x)
        return y + (F.linear(F.linear(x, self.A), self.B) * self.scale).to(y.dtype)

def inject(mod):
    n = 0
    for name, ch in list(mod.named_children()):
        if isinstance(ch, nn.Linear):
            setattr(mod, name, LoRALinear(ch)); n += 1
        else:
            n += inject(ch)
    return n

def sample_tracks_t(traj, qxy, qt, col=None):
    """[S,T,H,W,3] -> [T,N,3]; 支持稀疏布局 traj[S,T,1,Nq,3] + col 映射 (r1755)."""
    S, T, H, W, C = traj.shape
    ti = qt.long()
    N = len(ti)
    if col is not None and H == 1:
        sel = traj[ti]                        # [N,T,1,Nq,3]
        sel = sel.reshape(N, T, -1, C)
        idx = col.view(N, 1, 1, 1).expand(-1, T, 1, C)
        return sel.gather(2, idx)[:, :, 0, :].permute(1, 0, 2)
    xs = qxy[:, 0].round().long().clamp(0, W - 1)
    ys = qxy[:, 1].round().long().clamp(0, H - 1)
    flat = ys * W + xs
    sel = traj[ti].reshape(N, T, H * W, C)
    sel = sel.gather(2, flat.view(-1, 1, 1, 1).expand(-1, T, 1, C))
    return sel[:, :, 0, :].permute(1, 0, 2)


def make_col(qxy, src_w, smap, device):
    """复刻 omdata.sample_tracks 的稀疏列映射, 返回 [N] long (缺失记为 -1)."""
    xs = torch.clamp(torch.round(qxy[:, 0]).long(), 0, src_w - 1).cpu().numpy()
    ys = torch.round(qxy[:, 1]).long().cpu().numpy()
    out = []
    for x, y in zip(xs.tolist(), ys.tolist()):
        c = smap.get(int(y) * int(src_w) + int(x))
        out.append(-1 if c is None else int(c))
    return torch.as_tensor(out, device=device, dtype=torch.long)


def w2c_t(pw, c2w):
    R = c2w[:, :3, :3]; t = c2w[:, :3, 3]
    return torch.einsum("tij,tnj->tni", R.transpose(1, 2), pw - t[:, None, :])

def main():
    import omxfast.model as m, omxfast.data as omdata
    from bench import set_query_buf, infer
    dev = torch.device("cuda:0")
    set_comp(True)
    with m.composed_config() as cfg:
        model = m.build_model(cfg, device=dev)
    model.eval()
    for p in model.net.parameters(): p.requires_grad_(False)
    nlin = 0
    for t in ("head", "offset_head"):
        sub = getattr(model.net, t, None)
        if sub is not None: nlin += inject(sub)
    lora = [p for p in model.net.parameters() if p.requires_grad]
    ntr = sum(p.numel() for p in lora)
    print("[td] lora linears=%d trainable=%.3fM lr=%g lam=%g mu=%g steps=%d"
          % (nlin, ntr / 1e6, LR, LAM, MU, STEPS), flush=True)
    opt = torch.optim.AdamW(lora, lr=LR, weight_decay=0.0)

    files = omdata.list_clips(os.environ["OMNIX_DATA_ROOT"], "drivetrack")[:40]
    step = 0; t0 = time.time()
    for path in itertools.cycle(files):
        if step >= STEPS: break
        clip = omdata.load_clip(path, dataset="drivetrack", t_start=0,
                                seq_len=SEQ, device=dev, max_queries=MQ)
        if clip is None or getattr(clip, "batch", None) is None: continue
        set_query_buf(clip); b = clip.batch
        try:
            from omxfast.data import _SPARSE_MAP as _SM
            if _SM.get("map") is None:
                _f = [x for x in dir(omdata) if "sparse" in x.lower() or "fill_" in x.lower()]
                if hasattr(omdata, "fill_sparse_map"): omdata.fill_sparse_map(clip)
        except Exception: pass
        from omxfast.data import _SPARSE_MAP as SM2
        _qxy0 = torch.as_tensor(np.asarray(clip.query_xy), device=dev, dtype=torch.float32)
        _col = None
        if SM2.get("map") is not None:
            _col = make_col(_qxy0, int(SM2.get("W", 1)), SM2["map"], dev)
        with torch.no_grad():
            set_comp(False); t_out = infer(model, b, "release"); Ttr = t_out["trajectory"]
        set_comp(True)
        s_out = infer(model, b, "release"); Str = s_out["trajectory"]

        # L_teacher: Frobenius 相对差 (11-26 建议的 e_rel)
        l_teacher = (Str - Ttr.detach()).norm() / (Ttr.detach().norm() + 1e-8)
        # L_task: 多阈值软代理 (直接对齐 pts_within_thresh)
        _qxy = torch.as_tensor(np.asarray(clip.query_xy), device=dev, dtype=torch.float32)
        _qt = torch.as_tensor(np.asarray(clip.query_t), device=dev)
        pw = sample_tracks_t(Str[0].float(), _qxy, _qt, _col)
        pt = w2c_t(pw, s_out["camera_pose"][0].float())
        gt = torch.as_tensor(clip.gt_tracks, device=dev, dtype=torch.float32)
        vis = torch.as_tensor(clip.gt_visible, device=dev).bool()
        # median scaling: 与 tapvid3d_metrics 同口径
        with torch.no_grad():
            _m1 = torch.median(gt[vis].norm(dim=-1).float())
            _m2 = torch.median(pt[vis].norm(dim=-1).float())
            _sc = (_m1 / torch.clamp(_m2, min=1e-8))
        pt = pt * _sc
        K = torch.as_tensor(np.asarray(clip.intrinsics), device=dev, dtype=torch.float32)
        fmean = (K[0] * K[1]).clamp_min(1e-6).sqrt()
        err = (pt - gt).norm(dim=-1)                       # [T,N]
        z = gt[..., 2].abs()
        l_task = 0.0
        for k, c in THRESH.items():
            tau = c * z / fmean + 1e-8
            d = torch.clamp(err / tau, max=50.0)
            l_task = l_task + F.softplus((d - 1.0) / BETA)[vis].mean()
        l_task = l_task / len(THRESH)
        # L_preserve: LoRA 权重 L2
        l_pres = sum((p.float() ** 2).sum() for p in lora)
        loss = l_task + LAM * l_teacher + MU * l_pres

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.sqrt(sum((p.grad.float() ** 2).sum() for p in lora if p.grad is not None) + 1e-12)
        if step == 0 or step % 40 == 0:
            with torch.no_grad():
                e_gt = float((err[vis]).mean())
                print("[td] step=%3d loss=%.5f task=%.5f teach=%.6f |grad|=%.3e eGT=%.5f"
                      % (step, float(loss), float(l_task), float(l_teacher), float(gn), e_gt), flush=True)
        opt.step(); step += 1
    print("[td] trained %d steps in %.0fs" % (step, time.time() - t0), flush=True)

    # 实验A 的训后诊断: student-vs-teacher (Frobenius) 与 student-vs-GT
    dT, dG = [], []
    for path in files[:12]:
        clip = omdata.load_clip(path, dataset="drivetrack", t_start=0, seq_len=SEQ,
                                device=dev, max_queries=MQ)
        if clip is None or getattr(clip, "batch", None) is None: continue
        set_query_buf(clip); b = clip.batch
        with torch.no_grad():
            set_comp(False); Ttr = infer(model, b, "release")["trajectory"].float()
            set_comp(True);  o = infer(model, b, "release")
            Str = o["trajectory"].float()
            dT.append(float((Str - Ttr).norm() / (Ttr.norm() + 1e-8)))
            _qxy = torch.as_tensor(np.asarray(clip.query_xy), device=dev, dtype=torch.float32)
            _qt = torch.as_tensor(np.asarray(clip.query_t), device=dev)
            pw = sample_tracks_t(Str[0], _qxy, _qt, _col)
            pt = w2c_t(pw, o["camera_pose"][0].float())
            gt = torch.as_tensor(clip.gt_tracks, device=dev, dtype=torch.float32)
            vis = torch.as_tensor(clip.gt_visible, device=dev).bool()
            _m1 = torch.median(gt[vis].norm(dim=-1).float()); _m2 = torch.median(pt[vis].norm(dim=-1).float())
            pt_s = pt * (_m1 / torch.clamp(_m2, min=1e-8))
            dG.append(float((pt_s - gt).norm(dim=-1)[vis].mean()))
    set_comp(True)
    print("[td] AFTER: e_rel(Frob) student-vs-teacher mean=%.6f | mean |pt-gt|=%.5f"
          % (np.mean(dT), np.mean(dG)), flush=True)
    out = os.environ.get("TD_OUT", "tdiag_student.ckpt")
    sd = {"net." + k: v.detach().cpu() for k, v in model.net.state_dict().items()}
    torch.save({"state_dict": sd}, out)
    print("[td] saved ->", out, flush=True)

if __name__ == "__main__":
    main()
