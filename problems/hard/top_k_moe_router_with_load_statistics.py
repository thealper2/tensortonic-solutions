import torch

def topk_moe_router(x: torch.Tensor, w_router: torch.Tensor, expert_outputs: torch.Tensor, shared_output: torch.Tensor, k: int) -> dict:
    """
    Returns tensors in a dict: output, selected_experts, selected_weights, token_fraction, probability_mass.
    """
    dtype = x.dtype
    device = x.device

    xf = x.to(torch.float32)
    W = w_router.to(torch.float32)
    Eo = expert_outputs.to(torch.float32)
    shared = shared_output.to(torch.float32)

    T, D = xf.shape
    E = W.shape[1]
    Dout = Eo.shape[2]

    scores = xf @ W

    order = torch.argsort(scores, dim=1, descending=True, stable=True)
    selected = order[:, :k]

    selected_scores = torch.gather(scores, 1, selected)
    weights = torch.softmax(selected_scores, dim=1)

    idx = selected.unsqueeze(-1).expand(-1, -1, Dout)
    sel_outputs = torch.gather(Eo, 1, idx)

    routed = torch.einsum("tk,tkd->td", weights, sel_outputs)
    output = shared + routed

    mask = torch.zeros((T, E), dtype=torch.float32, device=device)
    mask.scatter_(1, selected, 1.0)
    token_fraction = mask.mean(dim=0)

    probs = torch.softmax(scores, dim=1)
    probability_mass = probs.mean(dim=0)

    return {
        "output": output.to(dtype),
        "selected_experts": selected.to(torch.int64),
        "selected_weights": weights.to(dtype),
        "token_fraction": token_fraction.to(dtype),
        "probability_mass": probability_mass.to(dtype),
    }