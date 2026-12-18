# Copyright © 2023-2024 Apple Inc.

import inspect
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn.functional as F

from .utils import tree_map


@dataclass
class BaseModelArgs:
    @classmethod
    def from_dict(cls, params):
        return cls(
            **{
                k: v
                for k, v in params.items()
                if k in inspect.signature(cls).parameters
            }
        )


def create_causal_mask(
    N: int,
    offset: int = 0,
    window_size: Optional[int] = None,
    right_padding: Optional[torch.Tensor] = None,
    left_padding: Optional[torch.Tensor] = None,
):
    rinds = torch.arange(offset + N)
    linds = torch.arange(offset, offset + N) if offset else rinds
    linds = linds[:, None]
    rinds = rinds[None]
    mask = linds >= rinds
    if window_size is not None:
        mask = mask & (linds < rinds + window_size)
    if right_padding is not None:
        mask = mask & (rinds < (offset + N) - right_padding.view(1, 1, 1, -1))
    if left_padding is not None:
        mask = mask & (left_padding.view(1, 1, 1, -1) <= rinds)
    return mask


def create_attention_mask(
    h, cache=None, window_size: Optional[int] = None, return_array: bool = False
):
    N = h.shape[1]
    if cache and hasattr(cache, "make_mask"):
        return cache.make_mask(N, return_array=return_array, window_size=window_size)
    if N == 1:
        return None
    offset = getattr(cache, "offset", 0) or 0
    if return_array or offset or (window_size and N > window_size):
        # offset > 0: queries are not at positions 0..N-1, so SDPA
        # is_causal would mask the cached prefix; use an explicit mask.
        return create_causal_mask(N, offset=offset, window_size=window_size)
    return "causal"


def create_ssm_mask(h, cache=None):
    if cache and hasattr(cache, "make_mask"):
        return cache.make_mask(h.shape[1])
    return None


def scaled_dot_product_attention(
    queries,
    keys,
    values,
    cache,
    scale: float,
    mask: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    B, n_heads, L_q, D = queries.shape
    n_kv_heads = keys.shape[1]
    L_k = keys.shape[2]

    # Handle GQA: expand KV heads to match Q heads
    if n_kv_heads != n_heads and n_heads % n_kv_heads == 0:
        n_rep = n_heads // n_kv_heads
        keys = (
            keys.unsqueeze(2).expand(-1, -1, n_rep, -1, -1).reshape(B, n_heads, L_k, D)
        )
        values = (
            values.unsqueeze(2)
            .expand(-1, -1, n_rep, -1, -1)
            .reshape(B, n_heads, L_k, values.shape[-1])
        )

    if sinks is not None:
        # A sink is a per-head logit in the softmax denominator (gpt-oss,
        # mimo), not an extra key/value token. Append it as one extra
        # score column, softmax, then drop that column before the
        # value matmul, so a large sink logit suppresses the output.
        scores = queries @ keys.transpose(-1, -2) * scale
        if isinstance(mask, str):
            offset = L_k - L_q
            causal = (
                torch.arange(offset, offset + L_q, device=queries.device)[:, None]
                >= torch.arange(L_k, device=queries.device)[None, :]
            )
            scores = scores.masked_fill(~causal, float("-inf"))
        elif mask is not None:
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, float("-inf"))
            else:
                scores = scores + mask.to(scores.dtype)
        sink_logits = sinks.to(scores.dtype).reshape(1, -1, 1, 1)
        sink_logits = sink_logits.expand(B, -1, L_q, 1)
        probs = torch.softmax(
            torch.cat([scores, sink_logits], dim=-1), dim=-1
        )
        return probs[..., :-1].to(values.dtype) @ values

    if isinstance(mask, str):
        out = F.scaled_dot_product_attention(
            queries, keys, values, attn_mask=None, is_causal=True, scale=scale
        )
        return out
    elif mask is not None:
        if mask.dtype == torch.bool:
            mask = torch.where(
                mask,
                torch.tensor(0.0, dtype=queries.dtype, device=queries.device),
                torch.tensor(float("-inf"), dtype=queries.dtype, device=queries.device),
            )
        out = F.scaled_dot_product_attention(
            queries, keys, values, attn_mask=mask, scale=scale
        )
        return out
    else:
        out = F.scaled_dot_product_attention(
            queries, keys, values, attn_mask=None, scale=scale
        )
        return out
