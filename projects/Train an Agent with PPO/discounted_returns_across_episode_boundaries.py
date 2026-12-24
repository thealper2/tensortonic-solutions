import torch


def discounted_returns(rewards: torch.Tensor, dones: torch.Tensor, last_value: torch.Tensor, gamma: float) -> torch.Tensor:
    """
    Returns a (T, N) tensor: the discounted return from every step of every environment.
    """
    r = rewards.to(torch.float32)
    d = dones.to(torch.float32)
    lv = last_value.to(torch.float32)

    T, N = r.shape
    out = torch.zeros(T, N, dtype=torch.float32, device=r.device)

    running = lv.clone()
    for t in range(T - 1, -1, -1):
        running = r[t] + gamma * (1.0 - d[t]) * running
        out[t] = running

    return out