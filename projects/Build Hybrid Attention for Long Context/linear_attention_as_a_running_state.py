import math
import torch


def linear_attention_recurrent(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> dict:
    """
    Returns causal linear attention computed one position at a time, plus the final state.
    """
    q = q.to(torch.float64)
    k = k.to(torch.float64)
    v = v.to(torch.float64)

    T = q.shape[0]
    key_dim = q.shape[1]
    value_dim = v.shape[1]

    S = torch.zeros(key_dim, value_dim, dtype=torch.float64, device=q.device)
    z = torch.zeros(key_dim, dtype=torch.float64, device=q.device)
    output = torch.zeros(T, value_dim, dtype=torch.float64, device=q.device)

    for t in range(T):
        S = S + torch.outer(k[t], v[t])
        z = z + k[t]

        num = q[t] @ S
        den = q[t] @ z
        output[t] = num / den

    return {
        "output": output,
        "state": S,
        "normalizer": z,
    }