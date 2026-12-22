import math


def kv_cache_capacity(num_layers: int, num_kv_heads: int, head_dim: int, bytes_per_value: int,
                      memory_bytes: int, max_seq_len: int, block_size: int, request_lengths: list[int]) -> dict:
    """
    Returns the KV cache bytes per token and how many requests fit with reserved and with paged memory.
    """
    bytes_per_token = 2 * num_layers * num_kv_heads * head_dim * bytes_per_value

    reserved_bytes_per_req = bytes_per_token * max_seq_len
    if reserved_bytes_per_req > 0:
        reserved_fit = memory_bytes // reserved_bytes_per_req
    else:
        reserved_fit = 0
    reserved_fit = min(reserved_fit, len(request_lengths))

    total_bytes = 0
    paged_fit = 0
    for n in request_lengths:
        blocks = math.ceil(n / block_size)
        req_bytes = blocks * block_size * bytes_per_token
        if total_bytes + req_bytes <= memory_bytes:
            total_bytes += req_bytes
            paged_fit += 1
        else:
            break

    return {
        "bytes_per_token": int(bytes_per_token),
        "reserved_fit": int(reserved_fit),
        "paged_fit": int(paged_fit),
    }