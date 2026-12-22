import torch


def a_tile_mask(M: int, K: int, BLOCK_M: int, BLOCK_K: int, pid_m: int, k_step: int) -> torch.Tensor:
    """
    Returns a BLOCK_M x BLOCK_K bool tensor, True where the block element lies inside A.
    """
    rows = pid_m * BLOCK_M + torch.arange(BLOCK_M)
    cols = k_step * BLOCK_K + torch.arange(BLOCK_K)
    return (rows[:, None] < M) & (cols[None, :] < K)