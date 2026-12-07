import torch

def vision_transformer_patchify(
    images: torch.Tensor, patch_height: int, patch_width: int,
) -> dict:
    """
    Returns a dict: tokens (image dtype), coordinates (int64 tensor).
    """
    B, C, H, W = images.shape
    ph, pw = patch_height, patch_width
    grid_h = H // ph
    grid_w = W // pw

    x = images.reshape(B, C, grid_h, ph, grid_w, pw)
    x = x.permute(0, 2, 4, 1, 3, 5)
    tokens = x.reshape(B, grid_h * grid_w, C * ph * pw)

    rows = torch.arange(grid_h, device=images.device)
    cols = torch.arange(grid_w, device=images.device)
    gr, gc = torch.meshgrid(rows, cols, indexing="ij")
    coordinates = torch.stack([gr.reshape(-1), gc.reshape(-1)], dim=-1).to(torch.int64)

    return {"tokens": tokens, "coordinates": coordinates}