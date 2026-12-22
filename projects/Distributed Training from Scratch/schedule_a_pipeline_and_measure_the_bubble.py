def pipeline_schedule(forward_ms: list[float], backward_ms: list[float], micro_batches: int) -> dict:
    """
    Returns the start time of every forward and backward pass in a GPipe schedule, the step time and the bubble fraction.
    """
    p = len(forward_ms)
    m = micro_batches
    
    forward_start = [[0.0] * m for _ in range(p)]
    backward_start = [[0.0] * m for _ in range(p)]
    
    for s in range(p):
        for j in range(m):
            t = 0.0
            if s > 0:
                t = max(t, forward_start[s - 1][j] + forward_ms[s - 1])
            if j > 0:
                t = max(t, forward_start[s][j - 1] + forward_ms[s])
            forward_start[s][j] = t
    
    for s in range(p - 1, -1, -1):
        for j in range(m):
            t = 0.0
            if s < p - 1:
                t = max(t, backward_start[s + 1][j] + backward_ms[s + 1])
            if j > 0:
                t = max(t, backward_start[s][j - 1] + backward_ms[s])
            else:
                t = max(t, forward_start[s][m - 1] + forward_ms[s])
            backward_start[s][j] = t
    
    step_ms = max(
        backward_start[s][m - 1] + backward_ms[s] for s in range(p)
    )
    
    busy = sum(m * (forward_ms[s] + backward_ms[s]) for s in range(p))
    bubble_fraction = 1.0 - busy / (p * step_ms)
    
    return {
        "forward_start": forward_start,
        "backward_start": backward_start,
        "step_ms": float(step_ms),
        "bubble_fraction": float(bubble_fraction),
    }