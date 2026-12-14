import math
import torch

def pairwise_elo_fit(
    num_models: int, model_a: torch.Tensor, model_b: torch.Tensor,
    outcomes: torch.Tensor, steps: int, learning_rate: int | float,
) -> dict:
    """
    Returns a dict: ratings, rankings, fitted_probabilities, component_ids (tensors), connected (bool).
    """
    device = outcomes.device
    N = num_models
    a = model_a.to(device=device, dtype=torch.int64)
    b = model_b.to(device=device, dtype=torch.int64)
    y = outcomes.to(device=device, dtype=torch.float64)
    M = y.shape[0]

    r = torch.zeros(N, dtype=torch.float64, device=device)

    ln10_400 = math.log(10.0) / 400.0
    ln10 = math.log(10.0)

    for _ in range(steps):
        if M == 0:
            continue
        diff = r[b] - r[a]
        p = 1.0 / (1.0 + torch.pow(torch.tensor(10.0, dtype=torch.float64, device=device), diff / 400.0))
        resid = y - p
        g = torch.zeros(N, dtype=torch.float64, device=device)
        g.index_add_(0, a, resid)
        g.index_add_(0, b, -resid)
        g = g * (ln10_400 / M)
        r = r + learning_rate * g
        r = r - r.mean()

    if M > 0:
        diff = r[b] - r[a]
        fitted = 1.0 / (1.0 + torch.pow(torch.tensor(10.0, dtype=torch.float64, device=device), diff / 400.0))
    else:
        fitted = torch.zeros(0, dtype=torch.float64, device=device)

    order = sorted(range(N), key=lambda i: (-r[i].item(), i))
    rankings = torch.tensor(order, dtype=torch.int64, device=device)

    parent = list(range(N))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            if rx < ry:
                parent[ry] = rx
            else:
                parent[rx] = ry

    for ai, bi in zip(a.tolist(), b.tolist()):
        union(ai, bi)

    roots = [find(i) for i in range(N)]
    root_to_comp = {}
    comp_ids = [0] * N
    next_comp = 0
    for i in range(N):
        rt = roots[i]
        if rt not in root_to_comp:
            root_to_comp[rt] = next_comp
            next_comp += 1
        comp_ids[i] = root_to_comp[rt]

    component_ids = torch.tensor(comp_ids, dtype=torch.int64, device=device)
    connected = (next_comp == 1)

    return {
        "ratings": r,
        "rankings": rankings,
        "fitted_probabilities": fitted,
        "connected": connected,
        "component_ids": component_ids,
    }