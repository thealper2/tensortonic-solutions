import math
import torch


def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple:
    """
    Returns (output, weights) where each position attends only to itself and earlier positions.
    """
    d = q.shape[-1]
    T = q.shape[-2]

    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d)

    mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
    scores = scores.masked_fill(~mask, float('-inf'))

    weights = torch.softmax(scores, dim=-1)
    output = torch.matmul(weights, v)

    return output.to(torch.float32), weights.to(torch.float32)