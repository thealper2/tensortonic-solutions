import torch


def normalized_adjacency(edges: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """
    Returns the symmetric normalized adjacency matrix with self loops, shape (num_nodes, num_nodes).
    """
    A = torch.zeros(num_nodes, num_nodes, dtype=torch.float32)

    if edges.numel() > 0:
        src = edges[:, 0].long()
        dst = edges[:, 1].long()
        A[src, dst] = 1.0
        A[dst, src] = 1.0

    A_tilde = A + torch.eye(num_nodes, dtype=torch.float32)
    deg = A_tilde.sum(dim=1)
    inv_sqrt = deg.pow(-0.5)

    norm_adj = inv_sqrt[:, None] * A_tilde * inv_sqrt[None, :]
    return norm_adj.to(torch.float32)
