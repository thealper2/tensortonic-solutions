import numpy as np

def time_based_split(timestamps: list, train_end: int, gap: int, val_end: int) -> dict:
    """
    Returns a dictionary with train_idx and val_idx as sorted integer NumPy arrays.
    """
    ts = np.asarray(timestamps, dtype=np.int64)
    positions = np.arange(len(ts))

    train_mask = ts < train_end
    val_start = train_end + gap
    val_mask = (ts >= val_start) & (ts < val_end)

    train_idx = positions[train_mask]
    val_idx = positions[val_mask]

    return {
        "train_idx": train_idx,
        "val_idx": val_idx,
    }