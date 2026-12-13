import torch

def linear_attention_duality(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> dict:
    """
    Returns a dict of tensors: parallel_output, recurrent_output, final_state.
    """
    dtype = q.dtype
    device = q.device

    qf = q.to(torch.float32)
    kf = k.to(torch.float32)
    vf = v.to(torch.float32)

    B, S, Dk = qf.shape
    Dv = vf.shape[2]

    outer = kf.unsqueeze(-1) * vf.unsqueeze(-2)
    states = torch.cumsum(outer, dim=1)
    parallel = torch.einsum("bsk,bskv->bsv", qf, states)

    state = torch.zeros((B, Dk, Dv), dtype=torch.float32, device=device)
    rec_out = []
    for t in range(S):
        kt = kf[:, t]
        vt = vf[:, t]
        state = state + kt.unsqueeze(-1) * vt.unsqueeze(-2)
        qt = qf[:, t]
        yt = torch.einsum("bk,bkv->bv", qt, state)
        rec_out.append(yt)
        
    recurrent = torch.stack(rec_out, dim=1)
    final_state = state

    return {
        "parallel_output": parallel.to(dtype),
        "recurrent_output": recurrent.to(dtype),
        "final_state": final_state.to(dtype),
    }