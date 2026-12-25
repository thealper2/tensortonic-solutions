import torch


def cautious_choice(weights: torch.Tensor, biases: torch.Tensor, state: torch.Tensor, candidates: torch.Tensor, caution: float) -> dict:
    """
    Returns every candidate's cautious score (mean minus caution times spread of the members' returns) and the best index.
    """
    W_all = weights.to(torch.float32)
    b_all = biases.to(torch.float32)
    s0 = state.to(torch.float32)
    C = candidates.to(torch.float32)

    M = W_all.shape[0]
    N, H, k = C.shape
    d = s0.shape[0]

    returns = torch.zeros(M, N, dtype=torch.float32)

    for m in range(M):
        W = W_all[m]
        b = b_all[m]
        states = s0.unsqueeze(0).repeat(N, 1)
        ret = torch.zeros(N, dtype=torch.float32)
        for t in range(H):
            actions_t = C[:, t, :]
            inp = torch.cat([states, actions_t], dim=1)
            out = inp @ W + b
            states = states + out[:, :d]
            ret = ret + out[:, d]
        returns[m] = ret

    mean_ret = returns.mean(dim=0)
    std_ret = returns.std(dim=0, correction=0)

    scores = mean_ret - caution * std_ret
    best = int(torch.argmax(scores).item())

    return {
        "scores": scores.to(torch.float32),
        "best": best,
    }
