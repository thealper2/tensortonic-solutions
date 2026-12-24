import torch


def clipped_surrogate_loss(new_log_probs: torch.Tensor, old_log_probs: torch.Tensor, advantages: torch.Tensor,
                           clip_eps: float) -> torch.Tensor:
    """
    Returns the PPO clipped policy loss as a 0-dimensional tensor that keeps its gradient.
    """
    ratio = torch.exp(new_log_probs - old_log_probs)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    per_action = torch.minimum(unclipped, clipped)
    return -per_action.mean()