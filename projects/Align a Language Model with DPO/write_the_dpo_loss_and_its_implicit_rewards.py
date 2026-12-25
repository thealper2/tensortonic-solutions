import torch
import torch.nn.functional as F


def dpo_loss(policy_chosen: torch.Tensor, policy_rejected: torch.Tensor, ref_chosen: torch.Tensor, ref_rejected: torch.Tensor, beta: float) -> tuple:
    """
    Returns (loss, chosen_rewards, rejected_rewards).
    """
    pc = policy_chosen.to(torch.float32)
    pr = policy_rejected.to(torch.float32)
    rc = ref_chosen.to(torch.float32)
    rr = ref_rejected.to(torch.float32)

    chosen_rewards = beta * (pc - rc)
    rejected_rewards = beta * (pr - rr)

    diff = chosen_rewards - rejected_rewards
    loss = -F.logsigmoid(diff).mean()

    return loss, chosen_rewards.detach().to(torch.float32), rejected_rewards.detach().to(torch.float32)
