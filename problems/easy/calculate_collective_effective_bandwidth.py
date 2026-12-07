def collective_bandwidth(payload_bytes: int, world_size: int, duration_seconds: float, collective: str) -> dict:
    """
    Returns a dict of floats: algorithm_bytes and bandwidth_bytes_per_second.
    """
    S = payload_bytes
    R = world_size
    t = duration_seconds

    if R == 1:
        return {"algorithm_bytes": 0.0, "bandwidth_bytes_per_second": 0.0}

    passes = 2 if collective == "all_reduce" else 1
    A = passes * S * (R - 1) / R
    B = A / t

    return {"algorithm_bytes": float(A), "bandwidth_bytes_per_second": float(B)}