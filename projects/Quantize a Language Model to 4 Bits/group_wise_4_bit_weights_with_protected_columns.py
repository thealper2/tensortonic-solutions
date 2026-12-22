import torch


def quantize_groups(weight: torch.Tensor, bits: int, group_size: int, keep_columns: list[int]) -> dict:
    """
    Returns int codes, one scale per group, the dequantized weight and the bits per weight.
    """
    w = weight.to(torch.float64)
    rows, cols = w.shape
    top = (1 << (bits - 1)) - 1
    n_groups = cols // group_size
    
    kept_mask = torch.zeros(cols, dtype=torch.bool, device=w.device)
    if len(keep_columns) > 0:
        kept_mask[torch.tensor(keep_columns, dtype=torch.long, device=w.device)] = True
    
    w_for_scale = w.clone()
    w_for_scale[:, kept_mask] = 0.0
    
    w_blocks = w_for_scale.reshape(rows, n_groups, group_size)
    amax = w_blocks.abs().amax(dim=2, keepdim=True)
    scales = torch.where(amax > 0, amax / top, torch.ones_like(amax))
    scales = scales.squeeze(2)
    
    scales_expanded = scales.repeat_interleave(group_size, dim=1)
    
    q_f = torch.round(w / scales_expanded)
    q_f = torch.clamp(q_f, -top, top)
    q_f[:, kept_mask] = 0.0
    q = q_f.to(torch.int8)
    
    dequant = q.to(torch.float64) * scales_expanded
    dequant[:, kept_mask] = w[:, kept_mask]
    
    k = len(keep_columns)
    r = rows
    c = cols
    n_s = rows * n_groups
    bits_per_weight = (r * (c - k) * bits + 16 * r * k + 16 * n_s) / (r * c)
    
    return {
        "q": q,
        "scales": scales,
        "dequantized": dequant,
        "bits_per_weight": float(bits_per_weight),
    }