import torch


def cem_update(weight: torch.Tensor, bias: torch.Tensor, state: torch.Tensor, mean: torch.Tensor, std: torch.Tensor,
               noise: torch.Tensor, num_elites: int, low: float, high: float) -> dict:
    """
    Returns the refitted mean and standard deviation and the indices of the elite candidates, best first.
    """
    W = weight.to(torch.float32)
    b = bias.to(torch.float32)
    s0 = state.to(torch.float32)
    mu = mean.to(torch.float32)
    sigma = std.to(torch.float32)
    z = noise.to(torch.float32)

    N, H, k = z.shape
    d = s0.shape[0]

    candidates = (mu.unsqueeze(0) + sigma.unsqueeze(0) * z).clamp(low, high)

    states = s0.unsqueeze(0).repeat(N, 1)
    returns = torch.zeros(N, dtype=torch.float32)

    for t in range(H):
        actions_t = candidates[:, t, :]
        inp = torch.cat([states, actions_t], dim=1)
        out = inp @ W + b
        states = states + out[:, :d]
        returns = returns + out[:, d]

    returns_list = returns.tolist()
    order = sorted(range(N), key=lambda i: (-returns_list[i], i))
    elites = order[:num_elites]

    elite_candidates = candidates[elites]

    new_mean = elite_candidates.mean(dim=0)
    new_std = elite_candidates.std(dim=0, unbiased=False)

    return {
        "mean": new_mean.to(torch.float32),
        "std": new_std.to(torch.float32),
        "elites": [int(i) for i in elites],
    }