import torch


def gae_advantages(rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor, last_value: torch.Tensor,
                   gamma: float, lam: float) -> tuple:
    """
    Returns (advantages, returns), two (T, N) tensors.
    """
    r = rewards.to(torch.float32)
    v = values.to(torch.float32)
    d = dones.to(torch.float32)
    lv = last_value.to(torch.float32)

    T, N = r.shape
    advantages = torch.zeros(T, N, dtype=torch.float32, device=r.device)

    next_value = lv.clone()
    running = torch.zeros(N, dtype=torch.float32, device=r.device)

    for t in range(T - 1, -1, -1):
        delta = r[t] + gamma * (1.0 - d[t]) * next_value - v[t]
        running = delta + gamma * lam * (1.0 - d[t]) * running
        advantages[t] = running
        next_value = v[t]

    returns = advantages + v
    return advantages, returns