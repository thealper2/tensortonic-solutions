import torch


def rollout_errors(weight: torch.Tensor, bias: torch.Tensor, states: torch.Tensor, actions: torch.Tensor, horizon: int) -> torch.Tensor:
    """
    Returns the average distance between imagined and real states after 1, 2, ..., horizon imagined steps.
    """
    W = weight.to(torch.float32)
    b = bias.to(torch.float32)
    S = states.to(torch.float32)
    A = actions.to(torch.float32)

    n_states = S.shape[0]
    T = n_states - 1
    d = S.shape[1]

    def step(s, a):
        inp = torch.cat([s, a])
        out = inp @ W + b
        return s + out[:d]

    errors = []
    for j in range(1, horizon + 1):
        total = 0.0
        n_starts = T - j + 1
        for t in range(n_starts):
            s_hat = S[t]
            for step_i in range(j):
                s_hat = step(s_hat, A[t + step_i])
            total += torch.norm(s_hat - S[t + j]).item()
        errors.append(total / n_starts)

    return torch.tensor(errors, dtype=torch.float32)