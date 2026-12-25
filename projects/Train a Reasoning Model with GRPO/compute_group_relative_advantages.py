import torch


def group_advantages(rewards: torch.Tensor, scale_by_std: bool, eps: float) -> torch.Tensor:
    """
    Returns the group-relative advantage of every answer, shape (P, G).
    """
    r = rewards.to(torch.float32)
    mean = r.mean(dim=1, keepdim=True)
    diff = r - mean

    if scale_by_std:
        std = r.std(dim=1, keepdim=True)
        return (diff / (std + eps)).to(torch.float32)
    else:
        return diff.to(torch.float32)