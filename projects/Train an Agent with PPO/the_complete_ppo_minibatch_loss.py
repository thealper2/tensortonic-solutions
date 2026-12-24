import torch
import torch.nn.functional as F


def ppo_loss(logits: torch.Tensor, actions: torch.Tensor, old_log_probs: torch.Tensor, advantages: torch.Tensor,
             returns: torch.Tensor, old_values: torch.Tensor, new_values: torch.Tensor,
             clip_eps: float, vf_coef: float, ent_coef: float) -> dict:
    """
    Returns {"policy_loss", "value_loss", "entropy", "total"}, each a 0-dimensional tensor.
    """
    logits = logits.to(torch.float32)
    actions = actions.to(torch.long)
    old_log_probs = old_log_probs.to(torch.float32)
    advantages = advantages.to(torch.float32)
    returns = returns.to(torch.float32)
    old_values = old_values.to(torch.float32)
    new_values = new_values.to(torch.float32)

    log_probs = F.log_softmax(logits, dim=-1)
    new_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)

    adv_mean = advantages.mean()
    adv_std = advantages.std() + 1e-8
    norm_adv = (advantages - adv_mean) / adv_std

    ratio = torch.exp(new_log_probs - old_log_probs)
    surr1 = ratio * norm_adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * norm_adv
    policy_loss = -torch.minimum(surr1, surr2).mean()

    v_clipped = old_values + torch.clamp(new_values - old_values, -clip_eps, clip_eps)
    err_unclipped = (new_values - returns) ** 2
    err_clipped = (v_clipped - returns) ** 2
    value_loss = 0.5 * torch.maximum(err_unclipped, err_clipped).mean()

    probs = F.softmax(logits, dim=-1)
    log_probs_all = F.log_softmax(logits, dim=-1)
    entropy = -(probs * log_probs_all).sum(dim=-1).mean()

    total = policy_loss + vf_coef * value_loss - ent_coef * entropy

    return {
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "entropy": entropy,
        "total": total,
    }