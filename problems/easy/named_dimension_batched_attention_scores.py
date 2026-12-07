import torch
import math

def attention_scores(q: torch.Tensor, k: torch.Tensor, num_heads: int) -> torch.Tensor:
    """
    Returns scores of shape (batch, heads, query_length, key_length).
    """
    dtype = q.dtype
    device = q.device

    B, Sq, D = q.shape
    Sk = k.shape[1]

    dh = D // num_heads

    qh = q.reshape(B, Sq, num_heads, dh).permute(0, 2, 1, 3)
    kh = k.reshape(B, Sk, num_heads, dh).permute(0, 2, 1, 3)

    scores = torch.einsum("bhqd,bhkd->bhqk", qh, kh)
    scores = scores / math.sqrt(dh)

    return scores