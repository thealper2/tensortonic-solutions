import torch


def moe_combine(x: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor, b2: torch.Tensor,
                gates: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """
    Returns a (T, d) tensor: for each token, the gate-weighted sum of its experts' outputs.
    """
    x = x.to(torch.float32)
    T, d = x.shape
    E = len(w1)

    out = torch.zeros(T, d, dtype=torch.float32, device=x.device)

    for e in range(E):
        mask = (indices == e)
        token_idx, slot_idx = torch.nonzero(mask, as_tuple=True)
        if token_idx.numel() == 0:
            continue

        v = x[token_idx]
        W1 = w1[e].to(torch.float32)
        b1e = b1[e].to(torch.float32)
        W2 = w2[e].to(torch.float32)
        b2e = b2[e].to(torch.float32)

        hidden = torch.relu(v @ W1 + b1e)
        expert_out = hidden @ W2 + b2e

        g = gates[token_idx, slot_idx].unsqueeze(1).to(torch.float32)
        weighted = expert_out * g

        out.index_add_(0, token_idx, weighted)

    return out.to(torch.float32)