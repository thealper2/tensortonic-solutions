import torch


def embed_patches(patches: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
                  class_token: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
    """
    Returns the (B, N + 1, D) token sequence: class token first, then the embedded patches, plus positions.
    """
    p = patches.to(torch.float32)
    w = weight.to(torch.float32)
    b = bias.to(torch.float32)
    c = class_token.to(torch.float32)
    pos = position.to(torch.float32)

    B = p.shape[0]

    embedded_patches = p @ w + b

    cls = c.unsqueeze(0).unsqueeze(0).expand(B, 1, -1)

    tokens = torch.cat([cls, embedded_patches], dim=1)
    tokens = tokens + pos.unsqueeze(0)

    return tokens.to(torch.float32)