import numpy as np

def coalescing_analysis(byte_addresses: np.ndarray, access_width_bytes: int = 4, cache_line_bytes: int = 128) -> dict:
    """
    Returns a dict: line_ids (int64 array), transaction_count (int), useful_byte_fraction (float).
    """
    a = np.asarray(byte_addresses, dtype=np.int64)
    W = access_width_bytes
    L = cache_line_bytes

    lines = set()
    byte_set = set()

    for start in a.tolist():
        for b in range(start, start + W):
            byte_set.add(b)
        s = start // L
        e = (start + W - 1) // L
        for line in range(s, e + 1):
            lines.add(line)

    line_ids = np.array(sorted(lines), dtype=np.int64)
    C = len(line_ids)
    U = len(byte_set)

    useful = U / (C * L)

    return {
        "line_ids": line_ids,
        "transaction_count": C,
        "useful_byte_fraction": float(useful),
    }