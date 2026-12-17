import math
import torch

def causal_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Returns the attention tensor with the same shape and dtype as q.
    """
    dtype = q.dtype
    device = q.device

    B, Hq, S, D = q.shape
    _, Hkv, _, _ = k.shape
    G = Hq // Hkv

    qf = q.to(torch.float32)
    kf = k.to(torch.float32)
    vf = v.to(torch.float32)

    qg = qf.reshape(B, Hkv, G, S, D)

    kg = kf.unsqueeze(2)
    vg = vf.unsqueeze(2)

    scores = torch.matmul(qg, kg.transpose(-2, -1)) / math.sqrt(D)

    causal = torch.triu(torch.ones(S, S, dtype=torch.bool, device=device), diagonal=1)
    scores = scores.masked_fill(causal[None, None, None, :, :], float("-inf"))

    attn = torch.softmax(scores, dim=-1)

    out = torch.matmul(attn, vg)

    out = out.reshape(B, Hq, S, D)

    return out.to(dtype)