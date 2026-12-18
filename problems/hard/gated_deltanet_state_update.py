import torch

def gated_deltanet_scan(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> dict:
    """
    Returns a dict of tensors: outputs and final_state.
    """
    B, S, Dk = q.shape
    Dv = v.shape[-1]
    device = q.device
    out_dtype = q.dtype

    qf = q.to(torch.float32)
    kf = k.to(torch.float32)
    vf = v.to(torch.float32)
    gf = gamma.to(torch.float32)
    bf = beta.to(torch.float32)

    S_t = torch.zeros(B, Dk, Dv, dtype=torch.float32, device=device)

    outputs = torch.zeros(B, S, Dv, dtype=torch.float32, device=device)

    I = torch.eye(Dk, dtype=torch.float32, device=device)

    for t in range(S):
        q_t = qf[:, t, :]
        k_t = kf[:, t, :]
        v_t = vf[:, t, :]
        g_t = gf[:, t]
        b_t = bf[:, t]

        kk = k_t.unsqueeze(2) * k_t.unsqueeze(1)

        b_kk = b_t.view(B, 1, 1) * kk
        M = I.unsqueeze(0) - b_kk

        g_M = g_t.view(B, 1, 1) * M
        first = torch.bmm(g_M, S_t)

        kv = k_t.unsqueeze(2) * v_t.unsqueeze(1)
        second = b_t.view(B, 1, 1) * kv

        S_t = first + second

        y_t = torch.bmm(q_t.unsqueeze(1), S_t).squeeze(1)
        outputs[:, t, :] = y_t

    return {
        "outputs": outputs.to(out_dtype),
        "final_state": S_t.to(out_dtype),
    }