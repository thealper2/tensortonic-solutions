import torch
import torch.nn.functional as F


def bradley_terry(score_a: torch.Tensor, score_b: torch.Tensor) -> torch.Tensor:
    """
    Returns P(a is preferred over b) for every pair.
    """
    a = score_a.to(torch.float32)
    b = score_b.to(torch.float32)
    diff = a - b
    return torch.sigmoid(diff).to(torch.float32)
