import math
import torch


def sliding_window_mask(seq_len: int, window: int) -> torch.Tensor:
    """
    Returns a seq_len by seq_len boolean mask: True where query i may see key j.
    """
    i = torch.arange(seq_len)[:, None]
    j = torch.arange(seq_len)[None, :]
    mask = (j <= i) & (i - j < window)
    return mask.to(torch.bool)