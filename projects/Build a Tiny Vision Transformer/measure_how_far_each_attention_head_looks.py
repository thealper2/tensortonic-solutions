import torch


def mean_attention_distance(weights: torch.Tensor, patch_size: int) -> torch.Tensor:
    """
    Returns a (H,) tensor: the average distance in pixels each head attends across.
    """
    w = weights.to(torch.float32)
    B, H, N, _ = w.shape
    g = int(round(N ** 0.5))
    
    idx = torch.arange(N)
    rows = idx // g
    cols = idx % g
    
    dr = (rows[:, None] - rows[None, :]).float()
    dc = (cols[:, None] - cols[None, :]).float()
    dist = patch_size * torch.sqrt(dr ** 2 + dc ** 2)
    
    per_query = (w * dist[None, None, :, :]).sum(dim=-1)
    mean_dist = per_query.mean(dim=(0, 2))
    
    return mean_dist.to(torch.float32)