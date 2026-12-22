import math
import torch


def safe_softmax(scores: torch.Tensor) -> torch.Tensor:
    """
    Returns the softmax of each row of scores without overflowing.
    """
    x = scores.to(torch.float64)
    row_max = x.max(dim=-1, keepdim=True).values
    all_neg_inf = torch.isinf(row_max) & (row_max < 0)
    safe_max = torch.where(all_neg_inf, torch.zeros_like(row_max), row_max)
    shifted = x - safe_max
    exp_vals = torch.exp(shifted)
    denom = exp_vals.sum(dim=-1, keepdim=True)
    denom = torch.where(denom == 0, torch.ones_like(denom), denom)
    result = exp_vals / denom
    result = torch.where(all_neg_inf, torch.zeros_like(result), result)
    return result.to(torch.float64)