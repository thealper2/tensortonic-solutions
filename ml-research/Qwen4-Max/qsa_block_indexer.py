import torch

def _unit_rms(rows, eps):
    # Scale both terms before squaring so large finite rows stay finite.
    root_eps = rows.new_tensor(eps ** 0.5)
    scale = torch.maximum(rows.abs().amax(dim=-1, keepdim=True), root_eps)
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    scaled = rows / scale
    mean_square = scaled.square().mean(dim=-1, keepdim=True)
    return scaled / torch.sqrt(mean_square + (root_eps / scale).square())

def zero_centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _unit_rms(x, eps) * (1 + weight)

def partial_rope(x: torch.Tensor, positions: torch.Tensor, rotary_dim: int, base: float) -> torch.Tensor:
    inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=x.dtype) / rotary_dim))
    freqs = positions.to(x.dtype).unsqueeze(-1) * inv_freq
    angles = torch.cat((freqs, freqs), dim=-1)
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    half = rotary_dim // 2
    rotated = torch.cat((-x_rot[..., half:], x_rot[..., :half]), dim=-1)
    return torch.cat((x_rot * angles.cos() + rotated * angles.sin(), x_pass), dim=-1)

def qsa_block_scores(hidden_states: torch.Tensor, query_projections: torch.Tensor, key_projection: torch.Tensor, query_norm_weight: torch.Tensor, key_norm_weight: torch.Tensor, block_size: int, rotary_dim: int, rope_base: float) -> torch.Tensor:
    """
    Returns the block importance scores shaped (seq_len, seq_len // block_size), with minus infinity for blocks that are not complete at the query.
    """
    x = hidden_states
    T = x.shape[0]
    H = query_projections.shape[0]
    d_h = query_projections.shape[1]
    device = x.device
    dtype = x.dtype
    
    queries = []
    for h in range(H):
        Wh = query_projections[h]
        q_raw = x @ Wh.T
        q_norm = zero_centered_rms_norm(q_raw, query_norm_weight)
        queries.append(q_norm)
    Q = torch.stack(queries, dim=0)
    
    q_positions = torch.arange(T, device=device)
    Q_flat = Q.reshape(H * T, d_h)
    q_pos_flat = q_positions.unsqueeze(0).expand(H, T).reshape(H * T)
    Q_rot = partial_rope(Q_flat, q_pos_flat, rotary_dim, rope_base).reshape(H, T, d_h)
    
    K_raw = x @ key_projection.T
    num_blocks = T // block_size
    
    if num_blocks == 0:
        return torch.zeros(T, 0, dtype=dtype, device=device)
    
    K_used = K_raw[:num_blocks * block_size].reshape(num_blocks, block_size, d_h).mean(dim=1)
    K_norm = zero_centered_rms_norm(K_used, key_norm_weight)
    
    k_positions = torch.arange(num_blocks, device=device) * block_size
    K_rot = partial_rope(K_norm, k_positions, rotary_dim, rope_base)
    
    dots = torch.einsum("htd,bd->htb", Q_rot, K_rot)
    relu_dots = torch.relu(dots)
    scores = relu_dots.sum(dim=0)
    
    b_idx = torch.arange(num_blocks, device=device)
    last_pos = b_idx * block_size + block_size - 1
    q_idx = torch.arange(T, device=device).unsqueeze(1)
    visible = last_pos.unsqueeze(0) <= q_idx
    
    scores = scores.masked_fill(~visible, float('-inf'))
    
    return scores.to(dtype)