import torch


def neighbor_mean_layer(edges: torch.Tensor, h: torch.Tensor, w_self: torch.Tensor, w_neigh: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """
    Returns own vector times w_self plus the neighbor mean times w_neigh plus bias, shape (n, k).
    """
    h = h.to(torch.float32)
    w_self = w_self.to(torch.float32)
    w_neigh = w_neigh.to(torch.float32)
    bias = bias.to(torch.float32)

    n = h.shape[0]
    d = h.shape[1]

    neigh_sum = torch.zeros_like(h)
    count = torch.zeros(n, dtype=torch.float32)

    if edges.numel() > 0:
        src = edges[:, 0].long()
        dst = edges[:, 1].long()

        neigh_sum = neigh_sum.index_add(0, src, h[dst])
        neigh_sum = neigh_sum.index_add(0, dst, h[src])

        count = count.index_add(0, src, torch.ones_like(src, dtype=torch.float32))
        count = count.index_add(0, dst, torch.ones_like(dst, dtype=torch.float32))

    neighbor_mean = neigh_sum / count.clamp(min=1.0).unsqueeze(1)

    out = h @ w_self + neighbor_mean @ w_neigh + bias
    return out.to(torch.float32)