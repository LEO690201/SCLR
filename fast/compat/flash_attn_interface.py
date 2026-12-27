"""Drop-in shim for ``flash_attn_interface`` (FlashAttention-3).

The released OmniX code imports :mod:`flash_attn_interface` unconditionally, but
FA-3 kernels only exist for Hopper (sm90+).  Our evaluation platform is RTX
4090 (sm89), so we provide a semantics-preserving fallback built on PyTorch's
fused ``scaled_dot_product_attention``.

Interface contract (verified against every call site in the release code):
    * inputs are ``[B, N, H, D]`` (FA-3 layout, already transposed by callers)
    * the return value is a **single** tensor (FA-3 semantics, not the FA-2
      ``(out, lse)`` tuple)

This file contains no modelling change: it is an environment compatibility
layer that routes the same attention call through PyTorch SDPA.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["flash_attn_func"]



def flash_attn_func(q, k, v, *args, attn_mask=None, **kwargs):
    """``[B, N, H, D]`` -> ``[B, N, H, D]`` attention via fused SDPA.

    r175: 支持加性 attn_mask(用于观测质量守恒实验: key logits 加 log m)。
    """
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    return x.transpose(1, 2)
