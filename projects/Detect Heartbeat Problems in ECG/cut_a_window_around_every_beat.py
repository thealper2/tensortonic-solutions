import torch


def cut_windows(signal: torch.Tensor, peaks: torch.Tensor, before: int, after: int) -> tuple:
    """
    Returns (windows, kept): a float32 tensor (k, before + after) and an int64 tensor (k,) of the beats kept.
    """
    x = signal.to(torch.float32)
    N = x.shape[0]
    width = before + after
    
    valid_positions = []
    starts = []
    for idx, p in enumerate(peaks):
        if p - before >= 0 and p + after <= N:
            valid_positions.append(idx)
            starts.append(p - before)
    
    if not valid_positions:
        return torch.zeros((0, width), dtype=torch.float32), torch.empty(0, dtype=torch.int64)
    
    starts_t = torch.tensor(starts, dtype=torch.int64)
    offsets = torch.arange(width, dtype=torch.int64)
    idx_table = starts_t[:, None] + offsets[None, :]
    windows = x[idx_table]
    kept = torch.tensor(valid_positions, dtype=torch.int64)
    
    return windows.to(torch.float32), kept
