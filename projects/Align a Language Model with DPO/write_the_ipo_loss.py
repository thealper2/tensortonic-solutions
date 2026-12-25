import torch
import torch.nn.functional as F


def ipo_loss(policy_chosen: torch.Tensor, policy_rejected: torch.Tensor, ref_chosen: torch.Tensor, ref_rejected: torch.Tensor, tau: float) -> torch.Tensor:
    """
    Returns the IPO loss as a 0-dimensional tensor.
    """
    pc = policy_chosen.to(torch.float32)
    pr = policy_rejected.to(torch.float32)
    rc = ref_chosen.to(torch.float32)
    rr = ref_rejected.to(torch.float32)

    chosen_log_ratio = pc - rc
    rejected_log_ratio = pr - rr
    h = chosen_log_ratio - rejected_log_ratio

    target = 1.0 / (2.0 * tau)
    loss = ((h - target) ** 2).mean()
    return loss