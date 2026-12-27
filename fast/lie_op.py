"""r17hu: SE(3) 李群时间重建算子（time_models.tex 末尾方法）
   (a) 测地线: G_t = G_m · exp(α log(G_m^{-1} G_{m+1}))
   (b) 累计三次 B 样条: G(u) = G_i ∏_{r=1..3} exp(B̃_r(u) Ω_{i+r}), Ω_k = log(G_{k-1}^{-1}G_k)
   评测口径与 fit_res3 一致: 相对轨迹误差 vs 不压缩目标 Y*。
"""
import os, glob, numpy as np

def hat(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], dtype=float)

def so3_exp(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + hat(w)
    k = hat(w / th)
    return np.eye(3) + np.sin(th) * k + (1 - np.cos(th)) * (k @ k)

def so3_log(R):
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-8:
        return np.zeros(3)
    if abs(np.pi - th) < 1e-6:
        A = (R + np.eye(3)) / 2
        w = np.sqrt(np.clip(np.diag(A), 0, None))
        i = int(np.argmax(w)); v = A[:, i] / max(w[i], 1e-12)
        return th * v / max(np.linalg.norm(v), 1e-12)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return th / (2 * np.sin(th)) * v

def Vmat(w):
    th = np.linalg.norm(w)
    K = hat(w)
    if th < 1e-12:
        return np.eye(3) + 0.5 * K
    return (np.eye(3) + (1 - np.cos(th)) / th**2 * K
            + (th - np.sin(th)) / th**3 * (K @ K))

def se3_exp(xi):
    w, v = xi[:3], xi[3:]
    return so3_exp(w), Vmat(w) @ v

def se3_log(R, t):
    w = so3_log(R)
    return np.concatenate([w, np.linalg.solve(Vmat(w), t)])

def se3_mul(R1, t1, R2, t2):
    return R1 @ R2, R1 @ t2 + t1

def se3_inv(R, t):
    return R.T, -R.T @ t

def gs6(c6):
    x1, y1 = c6[..., :3], c6[..., 3:6]
    x = x1 / np.maximum(np.linalg.norm(x1, axis=-1, keepdims=True), 1e-3)
    u2 = y1 - (y1 * x).sum(-1, keepdims=True) * x
    y = u2 / np.maximum(np.linalg.norm(u2, axis=-1, keepdims=True), 1e-3)
    return np.stack([x, y, np.cross(x, y)], axis=-1)

def bspline_cum(u):
    """累计三次 B 样条基 (Lovegrove 形式)"""
    b0 = (1 - u) ** 3 / 6.0
    b1 = (3 * u ** 3 - 6 * u ** 2 + 4) / 6.0
    b2 = (-3 * u ** 3 + 3 * u ** 2 + 3 * u + 1) / 6.0
    b3 = u ** 3 / 6.0
    w2 = 1.0 - b0            # B~2 = B2+B3+B4
    w3 = w2 - b1             # B~3 = B3+B4
    w4 = b3                  # B~4 = B4  (r17hz: 之前误写成 b2, 导致 u=0 处多转 1/6)
    return w2, w3, w4

def op_geo(Y, sel, t):
    """Y:[t,9] -> 每时刻 (R, T)"""
    M = len(sel)
    R = gs6(Y[sel][:, :6]); T = Y[sel][:, 6:9].copy()
    outR = np.empty((t, 3, 3)); outT = np.empty((t, 3))
    for tt in range(t):
        m = int(np.searchsorted(sel, tt, side="right") - 1); m = min(max(m, 0), M - 2)
        a, b = int(sel[m]), int(sel[m + 1])
        al = (tt - a) / max(b - a, 1)
        R1, t1 = R[m + 1], T[m + 1]
        Ri, ti = se3_inv(R[m], T[m])
        xi = se3_log(Ri @ R1, Ri @ (t1 - T[m]))
        dR, dt = se3_exp(xi * al)
        outR[tt], outT[tt] = se3_mul(R[m], T[m], dR, dt)
    return outR, outT

def op_bs(Y, sel, t):
    M = len(sel)
    R = gs6(Y[sel][:, :6]); T = Y[sel][:, 6:9].copy()
    Om = []
    for k in range(1, M):
        Ri, ti = se3_inv(R[k - 1], T[k - 1])
        Om.append(se3_log(Ri @ R[k], Ri @ (T[k] - T[k - 1])))
    Om = np.array(Om)                      # [M-1, 6]
    outR = np.empty((t, 3, 3)); outT = np.empty((t, 3))
    for tt in range(t):
        m = int(np.searchsorted(sel, tt, side="right") - 1); m = min(max(m, 0), M - 4)
        u = (tt - int(sel[m])) / max(int(sel[m + 1]) - int(sel[m]), 1)
        w2, w3, w4 = bspline_cum(u)
        Rr, tt_ = R[m], T[m]
        for k, wk in ((m + 0, w2), (m + 1, w3), (m + 2, w4)):
            xi = Om[k] * wk
            dR, dt = se3_exp(xi)
            Rr, tt_ = se3_mul(Rr, tt_, dR, dt)
        outR[tt], outT[tt] = Rr, tt_
    return outR, outT

def to_X(op, Y, P, TR):
    outR, outT = op
    idx = np.arange(Y.shape[0])
    R = gs6(Y[..., :6]); T = Y[..., 6:9]
    Rn = np.matmul(outR, np.swapaxes(R[idx, TR], -1, -2)[:, None])
    Tn = outT - T[idx, TR][:, None]
    pe = np.broadcast_to(P[:, None, :], (Y.shape[0], Y.shape[1], 3))
    return np.einsum("...ij,...j->...i", Rn, pe) + Tn

def lin_W(t, sel):
    M = len(sel); W = np.zeros((t, M))
    for tt in range(t):
        if tt <= sel[0]: W[tt, 0] = 1.0
        elif tt >= sel[-1]: W[tt, -1] = 1.0
        else:
            j = int(np.searchsorted(sel, tt, side="right") - 1)
            a, b = int(sel[j]), int(sel[j + 1]); al = (tt - a) / max(b - a, 1)
            W[tt, j] = 1 - al; W[tt, j + 1] = al
    return W

def main():
    # 自检
    np.random.seed(0)
    R = so3_exp(np.random.randn(3) * 0.7); tr = np.random.randn(3)
    xi0 = se3_log(R, tr); R2, t2 = se3_exp(xi0)
    print("[chk] exp∘log 往返: |R diff|=%.2e |t diff|=%.2e" % (np.abs(R2 - R).max(), np.abs(t2 - tr).max()))
    ddir = os.environ.get("SC_DUMP", os.path.expanduser("~/dqt"))
    files = sorted(glob.glob(os.path.join(ddir, "*_c*.npz")))
    M_ = int(os.environ.get("SC_M", "12")); split = int(os.environ.get("SC_SPLIT", "16"))
    SUB = int(os.environ.get("SC_SUB", "96"))
    errs = {"lin": [], "geo": [], "bs": []}
    for f in files:
        d = np.load(f)
        mot = d["motion"][0][:, :, 0] if d["motion"][0].ndim == 5 else d["motion"][0]
        p3 = d["pts3d"][0][:, 0] if d["pts3d"][0].ndim == 4 else d["pts3d"][0]
        tref = d["time_info"][0].astype(int)
        im, t, nq, _ = mot.shape
        S = im * nq
        Y = mot.reshape(S, t, 9); P = p3.reshape(S, 3); TR = np.repeat(tref, nq)
        if SUB > 0 and SUB < S:
            _ix = np.linspace(0, S - 1, SUB).round().astype(int)
            Y, P, TR = Y[_ix], P[_ix], TR[_ix]; S = SUB
        sel = np.round(np.linspace(0, t - 1, M_)).astype(int)
        Xs = to_X((gs6(Y[..., :6]), Y[..., 6:9].copy()), Y, P, TR)
        W0 = lin_W(t, sel)
        Yl = np.einsum("tm,smc->stc", W0, Y[:, sel, :])
        Xl = to_X((gs6(Yl[..., :6]), Yl[..., 6:9].copy()), Y, P, TR)
        errs["lin"].append(np.linalg.norm(Xl - Xs) / max(np.linalg.norm(Xs), 1e-9))
        # 逐样本做李群算子（用 clip 内所有样本的同一套锚点）
        def apply_op(fn):
            Rg = np.empty((S, t, 3, 3)); Tg = np.empty((S, t, 3))
            for s in range(S):
                Rg[s], Tg[s] = fn(Y[s], sel, t)
            return to_X((Rg, Tg), Y, P, TR)
        Xg = apply_op(op_geo); Xb = apply_op(op_bs)
        errs["geo"].append(np.linalg.norm(Xg - Xs) / max(np.linalg.norm(Xs), 1e-9))
        errs["bs"].append(np.linalg.norm(Xb - Xs) / max(np.linalg.norm(Xs), 1e-9))
        print("  clip %d  lin=%.5f geo=%.5f bs=%.5f" % (len(errs["lin"]) - 1, errs["lin"][-1], errs["geo"][-1], errs["bs"][-1]), flush=True)
    print("\n[lie] 相对轨迹误差（vs 不压缩目标 Y*，31 clips）")
    print("%-14s %10s %10s %10s" % ("算子", "均值", "中位数", "p90"))
    for k in ("lin", "geo", "bs"):
        a = np.array(errs[k])
        print("%-14s %10.5f %10.5f %10.5f" % (k, a.mean(), np.median(a), np.percentile(a, 90)))
    print("LIE_DONE")

if __name__ == "__main__":
    main()
