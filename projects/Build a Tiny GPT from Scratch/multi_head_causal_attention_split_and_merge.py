import math
import torch


def multi_head_causal_attention(x: torch.Tensor, w_qkv: torch.Tensor, b_qkv: torch.Tensor,
                                w_proj: torch.Tensor, b_proj: torch.Tensor, heads: int) -> torch.Tensor:
    """
    Returns a (B, T, D) tensor: causal self-attention with several heads, merged and projected.
    """
    B, T, D = x.shape
    h = D // heads

    qkv = torch.matmul(x, w_qkv) + b_qkv
    q, k, v = qkv.split(D, dim=-1)

    q = q.reshape(B, T, heads, h).transpose(1, 2)
    k = k.reshape(B, T, heads, h).transpose(1, 2)
    v = v.reshape(B, T, heads, h).transpose(1, 2)

    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(h)

    mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
    scores = scores.masked_fill(~mask, float('-inf'))

    weights = torch.softmax(scores, dim=-1)
    attn_out = torch.matmul(weights, v)

    merged = attn_out.transpose(1, 2).reshape(B, T, D)

    out = torch.matmul(merged, w_proj) + b_proj
    return out.to(torch.float32)