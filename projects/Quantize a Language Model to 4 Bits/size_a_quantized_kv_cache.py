def kv_cache_bytes(layers: int, kv_heads: int, head_dim: int, seq_len: int, batch: int, bits: int, group_size: int) -> dict:
    """
    Returns the size of a KV cache stored with the given bits per number.
    """
    N = 2 * layers * kv_heads * head_dim * seq_len * batch
    data_bytes = N * bits // 8
    if bits == 16:
        scale_bytes = 0
    else:
        scale_bytes = 4 * (N // group_size)
    total_bytes = data_bytes + scale_bytes
    compression = (2 * N) / total_bytes
    return {
        "elements": int(N),
        "data_bytes": int(data_bytes),
        "scale_bytes": int(scale_bytes),
        "total_bytes": int(total_bytes),
        "compression": float(compression),
    }