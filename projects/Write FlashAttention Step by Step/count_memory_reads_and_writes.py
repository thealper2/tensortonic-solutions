def count_memory_traffic(seq_len: int, head_dim: int, block_q: int, block_k: int, causal: bool) -> dict:
    """
    Returns how many numbers standard and tiled attention read from and write to main memory.
    """
    n = seq_len
    d = head_dim
    
    standard_reads = 3 * n * d + 2 * n * n
    standard_writes = 2 * n * n + n * d
    
    flash_reads = 0
    flash_writes = 0
    
    for q0 in range(0, n, block_q):
        q_rows = min(block_q, n - q0)
        q1 = q0 + q_rows - 1
        
        flash_reads += q_rows * d
        
        for k0 in range(0, n, block_k):
            k_rows = min(block_k, n - k0)
            if causal and k0 > q1:
                continue
            flash_reads += k_rows * d
            flash_reads += k_rows * d
        
        flash_writes += q_rows * d
    
    return {
        "standard_reads": int(standard_reads),
        "standard_writes": int(standard_writes),
        "flash_reads": int(flash_reads),
        "flash_writes": int(flash_writes),
    }