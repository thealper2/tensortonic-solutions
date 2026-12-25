import torch


def gcn_layer(edges: torch.Tensor, h: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """
    Returns the output of one GCN layer for every paper, shape (n, k), before any activation.
    """
    h = h.to(torch.float32)
    weight = weight.to(torch.float32)
    bias = bias.to(torch.float32)

    n = h.shape[0]

    messages = h @ weight

    deg = torch.ones(n, dtype=torch.float32)
    if edges.numel() > 0:
        src = edges[:, 0].long()
        dst = edges[:, 1].long()
        deg = deg.index_add(0, src, torch.ones_like(src, dtype=torch.float32))
        deg = deg.index_add(0, dst, torch.ones_like(dst, dtype=torch.float32))

    inv_sqrt = deg.pow(-0.5)

    out = inv_sqrt[:, None] * (inv_sqrt[:, None] * messages)

    if edges.numel() > 0:
        src = edges[:, 0].long()
        dst = edges[:, 1].long()

        scale_src = inv_sqrt[src]
        scale_dst = inv_sqrt[dst]

        contrib_to_src = (scale_src * scale_dst)[:, None] * messages[dst]
        out = out.index_add(0, src, contrib_to_src)

        contrib_to_dst = (scale_dst * scale_src)[:, None] * messages[src]
        out = out.index_add(0, dst, contrib_to_dst)

    out = out + bias
    return out.to(torch.float32)