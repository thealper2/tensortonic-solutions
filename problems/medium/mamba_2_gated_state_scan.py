import torch

def mamba2_gated_scan(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, gamma: torch.Tensor) -> dict:
    """
    Returns a dict of tensors: outputs and final_state.
    """
    dtype = q.dtype
    device = q.device

    qf = q.to(torch.float32)
    kf = k.to(torch.float32)
    vf = v.to(torch.float32)
    gf = gamma.to(torch.float32)

    B, S, Dk = qf.shape
    Dv = vf.shape[2]

    state = torch.zeros((B, Dk, Dv), dtype=torch.float32, device=device)
    outputs = []

    for t in range(S):
        g = gf[:, t].view(B, 1, 1)
        kt = kf[:, t]
        vt = vf[:, t]

        state = g * state + kt.unsqueeze(-1) * vt.unsqueeze(-2)

        qt = qf[:, t]
        yt = torch.einsum("bk,bkv->bv", qt, state)
        outputs.append(yt)

    out = torch.stack(outputs, dim=1)

    return {
        "outputs": out.to(dtype),
        "final_state": state.to(dtype),
    }