from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def log_mass_scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_mass_bias: Optional[torch.Tensor],
    causal_mask: Optional[torch.Tensor] = None,
    is_causal: bool = False,
) -> torch.Tensor:
    """Training-free GQA attention with exact log(w_a) temporal-anchor mass bias."""
    bsz, h_q, l_q, _ = query.shape
    h_kv, l_k = key.shape[1], key.shape[2]
    g = h_q // h_kv

    if g > 1:
        key_exp = key.repeat_interleave(g, dim=1)
        val_exp = value.repeat_interleave(g, dim=1)
        bias_exp = (
            log_mass_bias.repeat_interleave(g, dim=1) if log_mass_bias is not None else None
        )
    else:
        key_exp, val_exp, bias_exp = key, value, log_mass_bias

    attn_bias: Optional[torch.Tensor] = None
    if bias_exp is not None:
        attn_bias = bias_exp.to(dtype=query.dtype, device=query.device).expand(bsz, h_q, l_q, l_k)
    if causal_mask is not None:
        c_mask = causal_mask.to(dtype=query.dtype, device=query.device)
        attn_bias = c_mask if attn_bias is None else (attn_bias + c_mask)
    elif is_causal and l_q > 1 and attn_bias is not None:
        tri = torch.full((l_q, l_k), float("-inf"), dtype=query.dtype, device=query.device)
        tri = torch.triu(tri, diagonal=l_k - l_q + 1)
        attn_bias = attn_bias + tri.unsqueeze(0).unsqueeze(0)

    return F.scaled_dot_product_attention(
        query,
        key_exp,
        val_exp,
        attn_mask=attn_bias,
        dropout_p=0.0,
        is_causal=(is_causal and attn_bias is None and l_q > 1),
    )
