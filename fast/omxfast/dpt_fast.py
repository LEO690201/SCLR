"""DualDPT 的死计算裁剪(运行期 patch, 不改 site-packages)。

公开实现里 `DualDPT._fuse()` 会对**每一级** aux 金字塔都执行
`scratch.output_conv1_aux[i]`(每级是 aux_out1_conv_num 层 3x3 卷积, 默认 5 层),
但 `DualDPT._forward_impl()` 只消费 `fused_aux_pyr[-1]`。
因此除最后一级之外的 pre-head 是**死计算**, 替换为 Identity 后数值完全不变,
可省下这部分卷积时间(强基线收益, 不作为论文主张)。
"""
from __future__ import annotations

import os


def apply_dpt_skip_dead_aux(model=None, enable=None):
    if enable is None:
        enable = os.environ.get("OMNIX_DPT_SKIP_DEAD_AUX", "1") == "1"
    if not enable or model is None:
        return model
    try:
        aux = model.net.head.scratch.output_conv1_aux
    except AttributeError:
        print("[dpt-fast] 找不到 head.scratch.output_conv1_aux, 跳过", flush=True)
        return model
    import torch.nn as nn

    n = len(aux)
    if n <= 1:
        return model
    for i in range(n - 1):
        if not isinstance(aux[i], nn.Identity):
            aux[i] = nn.Identity()
    print(f"[dpt-fast] 跳过 {n-1}/{n} 级死 aux pre-head(只保留最后一级)", flush=True)
    return model
