import math


def gpu_occupancy(
    threads_per_block: int, registers_per_thread: int, shared_mem_per_block: int,
    max_threads_per_sm: int, max_warps_per_sm: int, max_blocks_per_sm: int,
    max_registers_per_sm: int, max_shared_mem_per_sm: int, warp_size: int = 32,
) -> dict:
    """
    Returns a dict: blocks_per_sm (int), resident_warps (int), occupancy (float).
    """
    T = threads_per_block
    W = warp_size

    w = (T + W - 1) // W
    effective_threads = w * W
    reg_per_block = registers_per_thread * effective_threads

    limits = []

    limits.append(max_threads_per_sm // effective_threads if effective_threads > 0 else max_threads_per_sm)

    limits.append(max_warps_per_sm // w if w > 0 else max_warps_per_sm)

    limits.append(max_blocks_per_sm)

    if reg_per_block > 0:
        limits.append(max_registers_per_sm // reg_per_block)

    if shared_mem_per_block > 0:
        limits.append(max_shared_mem_per_sm // shared_mem_per_block)

    b = min(limits)
    if b < 0:
        b = 0

    resident_warps = b * w
    occupancy = resident_warps / max_warps_per_sm if max_warps_per_sm > 0 else 0.0

    return {
        "blocks_per_sm": int(b),
        "resident_warps": int(resident_warps),
        "occupancy": float(occupancy),
    }