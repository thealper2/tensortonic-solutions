def pipeline_bubble_utilization(num_stages: int, num_microbatches: int, include_backward: bool) -> dict:
    """
    Returns a dict: schedule, bubble_slots, total_slots, utilization.
    """
    p = num_stages
    m = num_microbatches
    T = m + p - 1
    
    schedule = []
    
    for t in range(T):
        slot = []
        for s in range(p):
            i = t - s
            if 0 <= i < m:
                slot.append(f"F{i}")
            else:
                slot.append(None)
        schedule.append(slot)
    
    if include_backward:
        for u in range(T):
            slot = []
            for s in range(p):
                i = m - 1 - (u - (p - 1 - s))
                if 0 <= i < m:
                    slot.append(f"B{i}")
                else:
                    slot.append(None)
            schedule.append(slot)
    
    q = 2 if include_backward else 1
    useful = q * p * m
    total = q * T * p
    bubbles = total - useful
    utilization = useful / total
    
    return {
        "schedule": schedule,
        "bubble_slots": bubbles,
        "total_slots": total,
        "utilization": utilization,
    }
