import torch
import torch.nn.functional as F


def reward_metrics(policy_chosen: torch.Tensor, policy_rejected: torch.Tensor, ref_chosen: torch.Tensor, ref_rejected: torch.Tensor, beta: float) -> dict:
    """
    Returns the average rewards, the margin, and the reward accuracy.
    """
    pc = policy_chosen.to(torch.float32)
    pr = policy_rejected.to(torch.float32)
    rc = ref_chosen.to(torch.float32)
    rr = ref_rejected.to(torch.float32)

    chosen_reward = beta * (pc - rc)
    rejected_reward = beta * (pr - rr)
    margin = chosen_reward - rejected_reward

    return {
        "chosen_reward": float(chosen_reward.mean().item()),
        "rejected_reward": float(rejected_reward.mean().item()),
        "margin": float(margin.mean().item()),
        "accuracy": float((chosen_reward > rejected_reward).float().mean().item()),
    }