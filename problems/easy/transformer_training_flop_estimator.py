def flop_estimator(matmuls: list[list[int]], attention_flops: int = 0) -> dict:
    """
    Returns integer forward_flops, backward_flops, and total_flops in a dictionary.
    """
    mm_flops = 0
    for B, D, K in matmuls:
        mm_flops += 2 * B * D * K

    forward = mm_flops + attention_flops
    backward = 2 * forward
    total = forward + backward

    return {
        "forward_flops": forward,
        "backward_flops": backward,
        "total_flops": total,
    }