def causal_tile_map(seq_len: int, block_q: int, block_k: int) -> list[list[str]]:
    """
    Returns "full", "partial" or "skip" for every pair of query tile and key tile.
    """
    q_starts = list(range(0, seq_len, block_q))
    k_starts = list(range(0, seq_len, block_k))

    result = []
    for q0 in q_starts:
        q1 = min(q0 + block_q, seq_len) - 1
        row = []
        for k0 in k_starts:
            k1 = min(k0 + block_k, seq_len) - 1
            if k0 > q1:
                row.append("skip")
            elif k1 <= q0:
                row.append("full")
            else:
                row.append("partial")
        result.append(row)

    return result