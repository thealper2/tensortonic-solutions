import torch

def _unit_rms(rows, eps):
    # Scale both terms before squaring so large finite rows stay finite.
    root_eps = rows.new_tensor(eps ** 0.5)
    scale = torch.maximum(rows.abs().amax(dim=-1, keepdim=True), root_eps)
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    scaled = rows / scale
    mean_square = scaled.square().mean(dim=-1, keepdim=True)
    return scaled / torch.sqrt(mean_square + (root_eps / scale).square())

def normalize_branches(branches: torch.Tensor, norm_weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _unit_rms(branches, eps) * (1 + norm_weight)

def gated_residual_write(branches: torch.Tensor, norm_weight: torch.Tensor, write_weight: torch.Tensor, sublayer_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns a tuple of the updated branches shaped (batch, seq_len, branches, d) and the write scales shaped (batch, seq_len, branches).
    """
    dtype = branches.dtype
    B, T, nr, d = branches.shape

    R_hat = normalize_branches(branches, norm_weight.to(dtype), eps=1e-6)

    vec = R_hat.reshape(B, T, nr * d)

    w = write_weight.to(dtype)
    logits = (vec @ w.T) / float(nr)
    scales = 2.0 * torch.sigmoid(logits)

    y = sublayer_output.to(dtype).unsqueeze(-2)
    updated = branches + scales.unsqueeze(-1) * y

    return updated, scales
