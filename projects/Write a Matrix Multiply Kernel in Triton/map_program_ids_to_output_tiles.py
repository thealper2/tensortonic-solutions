def tile_order(M: int, N: int, BLOCK_M: int, BLOCK_N: int, GROUP_M: int) -> list:
    """
    Returns [tile_row, tile_col] for every program id, in program id order.
    """
    tiles_m = -(-M // BLOCK_M)
    tiles_n = -(-N // BLOCK_N)
    total = tiles_m * tiles_n

    per_group = GROUP_M * tiles_n
    result = []

    for pid in range(total):
        group_id = pid // per_group
        first_pid_m = group_id * GROUP_M
        rows_in_group = min(tiles_m - first_pid_m, GROUP_M)
        within = pid % per_group
        pid_m = first_pid_m + (within % rows_in_group)
        pid_n = within // rows_in_group
        result.append([int(pid_m), int(pid_n)])

    return result