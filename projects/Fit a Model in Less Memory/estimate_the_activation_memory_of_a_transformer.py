def activation_memory(seq_len: int, batch: int, hidden: int, heads: int, layers: int, recompute: str) -> dict:
    """
    Returns the activation bytes kept for backward per layer and in total.
    """
    s = seq_len
    b = batch
    h = hidden
    a = heads

    if recompute == "none":
        per_layer = 34 * s * b * h + 5 * a * s * s * b
    elif recompute == "selective":
        per_layer = 34 * s * b * h
    elif recompute == "full":
        per_layer = 2 * s * b * h
    else:
        raise ValueError(f"Unknown recompute: {recompute}")

    return {
        "per_layer_bytes": int(per_layer),
        "total_bytes": int(per_layer * layers),
    }