import torch

def grpo_group_advantages(
    rewards: torch.Tensor, group_ids: torch.Tensor, epsilon: int | float = 1e-8,
) -> dict:
    """
    Returns a dict: advantages (reward dtype), active_group_mask (Boolean tensor), active_group_count (int).
    """
    dtype = rewards.dtype
    device = rewards.device

    if rewards.numel() == 0:
        empty_mask = torch.zeros(0, dtype=torch.bool, device=device)
        return {
            "advantages": torch.zeros_like(rewards),
            "active_group_mask": empty_mask,
            "active_group_count": 0,
        }

    r = rewards
    g = group_ids.to(device=device)

    num_groups = int(g.max().item()) + 1
    advantages = torch.zeros_like(r)
    active_mask = torch.zeros(num_groups, dtype=torch.bool, device=device)

    for gid in range(num_groups):
        mask = g == gid
        if not mask.any():
            continue
        group_rewards = r[mask]
        if torch.all(group_rewards == group_rewards[0]):
            continue

        mean = group_rewards.mean()
        var = group_rewards.var(unbiased=False)
        std = torch.sqrt(var)
        advantages[mask] = (group_rewards - mean) / (std + epsilon)
        active_mask[gid] = True

    active_count = int(active_mask.sum().item())

    return {
        "advantages": advantages.to(dtype),
        "active_group_mask": active_mask,
        "active_group_count": active_count,
    }
