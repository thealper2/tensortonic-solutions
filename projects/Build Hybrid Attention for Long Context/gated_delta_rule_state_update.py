import math
import torch


def gated_delta_rule(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                     alpha: torch.Tensor, beta: torch.Tensor) -> dict:
    """
    Returns the output at every position and the final state of the gated delta rule.
    """
    q = q.to(torch.float64)
    k = k.to(torch.float64)
    v = v.to(torch.float64)
    alpha = alpha.to(torch.float64)
    beta = beta.to(torch.float64)

    T = q.shape[0]
    key_dim = q.shape[1]
    value_dim = v.shape[1]

    I = torch.eye(key_dim, dtype=torch.float64, device=q.device)
    S = torch.zeros(value_dim, key_dim, dtype=torch.float64, device=q.device)
    output = torch.zeros(T, value_dim, dtype=torch.float64, device=q.device)

    for t in range(T):
        kt = k[t]
        vt = v[t]
        erase = I - beta[t] * torch.outer(kt, kt)
        S = alpha[t] * (S @ erase) + beta[t] * torch.outer(vt, kt)
        output[t] = S @ q[t]

    return {
        "output": output,
        "state": S,
    }