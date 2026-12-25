import torch


def random_shooting(weight: torch.Tensor, bias: torch.Tensor, state: torch.Tensor, candidates: torch.Tensor) -> dict:
    """
    Returns the index of the candidate with the highest predicted return, its first action, and that return.
    """
    W = weight.to(torch.float32)
    b = bias.to(torch.float32)
    s0 = state.to(torch.float32)
    C = candidates.to(torch.float32)

    N, H, k = C.shape
    d = s0.shape[0]

    states = s0.unsqueeze(0).repeat(N, 1)
    returns = torch.zeros(N, dtype=torch.float32)

    for t in range(H):
        actions_t = C[:, t, :]
        inp = torch.cat([states, actions_t], dim=1)
        out = inp @ W + b
        states = states + out[:, :d]
        returns = returns + out[:, d]

    best_index = int(torch.argmax(returns).item())
    best_action = C[best_index, 0, :]
    best_return = float(returns[best_index].item())

    return {
        "index": best_index,
        "action": best_action.to(torch.float32),
        "return": best_return,
    }