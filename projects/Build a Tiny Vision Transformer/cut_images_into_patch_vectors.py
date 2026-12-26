import torch


def patchify(images: torch.Tensor, patch_size: int) -> torch.Tensor:
    """
    Returns a (B, N, C * P * P) tensor: every patch of every image, flattened, in reading order.
    """
    x = images.to(torch.float32)
    B, C, H, W = x.shape
    P = patch_size
    gh = H // P
    gw = W // P
    x = x.reshape(B, C, gh, P, gw, P)
    x = x.permute(0, 2, 4, 1, 3, 5)
    x = x.reshape(B, gh * gw, C * P * P)
    return x.to(torch.float32)