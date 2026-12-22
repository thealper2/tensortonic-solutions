def tile_traffic(M: int, N: int, K: int, BLOCK_M: int, BLOCK_N: int, bytes_per_element: int) -> dict:
    """
    Returns the bytes of A, B and C moved to or from global memory, and their total.
    """
    tiles_m = -(-M // BLOCK_M)
    tiles_n = -(-N // BLOCK_N)
    
    a_bytes = M * K * tiles_n * bytes_per_element
    b_bytes = K * N * tiles_m * bytes_per_element
    c_bytes = M * N * bytes_per_element
    
    return {
        "a_bytes": int(a_bytes),
        "b_bytes": int(b_bytes),
        "c_bytes": int(c_bytes),
        "total_bytes": int(a_bytes + b_bytes + c_bytes),
    }