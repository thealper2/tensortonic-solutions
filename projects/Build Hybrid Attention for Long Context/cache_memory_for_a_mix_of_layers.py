def cache_bytes(layer_types: list, seq_len: int, kv_heads: int, head_dim: int, window: int,
                bytes_per_value: int) -> dict:
    """
    Returns the bytes each layer keeps after seq_len tokens, and their total.
    """
    per_layer = []
    for lt in layer_types:
        if lt == "full":
            count = 2 * kv_heads * head_dim * seq_len
        elif lt == "sliding":
            count = 2 * kv_heads * head_dim * min(seq_len, window)
        elif lt == "linear":
            count = kv_heads * head_dim * head_dim
        else:
            raise ValueError(f"Unknown layer type: {lt}")
        per_layer.append(int(count * bytes_per_value))
    return {
        "per_layer": per_layer,
        "total": int(sum(per_layer)),
    }