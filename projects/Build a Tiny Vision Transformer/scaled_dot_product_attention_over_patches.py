import math
import torch


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple:
    """
    Returns (output, weights): output (B, H, N, d) and attention weights (B, H, N, N).
    """
    q = q.to(torch.float32)
    k = k.to(torch.float32)
    v = v.to(torch.float32)
    d = q.shape[-1]
    scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(d)
    weights = torch.softmax(scores, dim=-1)
    output = torch.matmul(weights, v)
    return output.to(torch.float32), weights.to(torch.float32)