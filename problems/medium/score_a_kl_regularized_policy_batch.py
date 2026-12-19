import torch

def kl_regularized_policy_objective(
    policy_log_probs: torch.Tensor, reference_log_probs: torch.Tensor,
    rewards: torch.Tensor, response_mask: torch.Tensor, beta: int | float,
) -> dict:
    """
    Returns a dict: objective (scalar), penalized_rewards and sampled_divergences (float32 tensors).
    """
    device = policy_log_probs.device

    p = policy_log_probs.to(torch.float32)
    r = reference_log_probs.to(torch.float32)
    rew = rewards.to(torch.float32)
    mask = response_mask.to(torch.float32)

    log_ratio = p - r
    masked = log_ratio * mask
    sampled_divergences = masked.sum(dim=-1)

    penalized_rewards = rew - float(beta) * sampled_divergences

    if penalized_rewards.numel() == 0:
        objective = torch.zeros((), dtype=torch.float32, device=device)
    else:
        objective = penalized_rewards.mean()

    return {
        "objective": objective,
        "penalized_rewards": penalized_rewards,
        "sampled_divergences": sampled_divergences,
    }