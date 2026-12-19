import torch

def rotary_embed(
    q: torch.Tensor, k: torch.Tensor,
    positions: torch.Tensor, inv_freq: torch.Tensor,
) -> dict:
    """
    Returns q_rotated and k_rotated tensors in a dictionary.
    """
    device = q.device
    B, H, S, D = q.shape
    half = D // 2

    pos = positions.to(torch.float32)
    freq = inv_freq.to(torch.float32)
    angles = pos.unsqueeze(-1) * freq

    cos = torch.cos(angles)
    sin = torch.sin(angles)

    def rotate(t):
        orig_dtype = t.dtype
        tf = t.to(torch.float32)
        x_even = tf[..., 0::2]
        x_odd = tf[..., 1::2]

        if angles.dim() == 2:
            c = cos.unsqueeze(0).unsqueeze(0)
            s = sin.unsqueeze(0).unsqueeze(0)
        else:
            c = cos.unsqueeze(1)
            s = sin.unsqueeze(1)

        out_even = x_even * c - x_odd * s
        out_odd = x_even * s + x_odd * c

        stacked = torch.stack([out_even, out_odd], dim=-1)
        result = stacked.flatten(-2)
        return result.to(orig_dtype)

    return {
        "q_rotated": rotate(q),
        "k_rotated": rotate(k),
    }