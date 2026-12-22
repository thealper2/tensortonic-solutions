import math
import torch


def assign_with_capacity(indices: torch.Tensor, num_experts: int, capacity_factor: float) -> dict:
    """
    Returns {"keep": bool (T, k), "load": int64 (E,), "dropped": int}.
    """
    T, k = indices.shape
    E = num_experts

    C = math.floor(capacity_factor * T * k / E)

    keep = torch.zeros(T, k, dtype=torch.bool, device=indices.device)
    load = torch.zeros(E, dtype=torch.int64, device=indices.device)
    dropped = 0

    for slot in range(k):
        for t in range(T):
            e = int(indices[t, slot].item())
            if load[e].item() < C:
                keep[t, slot] = True
                load[e] += 1
            else:
                dropped += 1

    return {
        "keep": keep,
        "load": load,
        "dropped": int(dropped),
    }