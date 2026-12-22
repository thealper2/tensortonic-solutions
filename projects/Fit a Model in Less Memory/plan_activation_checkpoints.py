def plan_checkpoints(n_layers: int, layer_bytes: int, boundary_bytes: int, budget_bytes: int) -> dict:
    """
    Returns the best segment length, the stored inputs, the peak bytes, and whether it fits.
    """
    n = n_layers
    m = layer_bytes
    c = boundary_bytes

    baseline = n * m
    best_peak = baseline
    best_k = 0

    for k in range(1, n + 1):
        segments = (n + k - 1) // k
        peak = segments * c + k * m
        if peak < best_peak:
            best_peak = peak
            best_k = k

    if best_k == 0:
        return {
            "segment_length": 0,
            "stored_inputs": [],
            "peak_bytes": int(baseline),
            "fits": bool(baseline <= budget_bytes),
        }

    stored_inputs = list(range(0, n, best_k))
    return {
        "segment_length": int(best_k),
        "stored_inputs": stored_inputs,
        "peak_bytes": int(best_peak),
        "fits": bool(best_peak <= budget_bytes),
    }