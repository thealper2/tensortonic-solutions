def kernel_timeline_utilization(separate_intervals, fused_intervals, separate_sm_count, fused_sm_count):
    """
    Returns: dictionary containing timeline metrics and speedup
    """
    def analyze(intervals, sm_count):
        by_proc = {}
        for proc, start, end in intervals:
            if end <= start:
                continue
            by_proc.setdefault(proc, []).append((start, end))
        
        merged_by_proc = {}
        makespan = 0
        for proc, ranges in by_proc.items():
            ranges.sort()
            merged = []
            for s, e in ranges:
                if merged and s <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], e))
                else:
                    merged.append((s, e))
            merged_by_proc[proc] = merged
            makespan = max(makespan, merged[-1][1])
        
        busy_time = 0
        idle_tails = []
        for p in range(sm_count):
            ranges = merged_by_proc.get(p, [])
            proc_busy = sum(e - s for s, e in ranges)
            busy_time += proc_busy
            if ranges:
                idle_tails.append(makespan - ranges[-1][1])
            else:
                idle_tails.append(makespan)
        
        if sm_count > 0 and makespan > 0:
            utilization = busy_time / (sm_count * makespan)
        else:
            utilization = 0.0
        
        return {
            "makespan": makespan,
            "busy_time": busy_time,
            "utilization": utilization,
            "idle_tails": idle_tails,
        }
    
    sep = analyze(separate_intervals, separate_sm_count)
    fus = analyze(fused_intervals, fused_sm_count)
    
    if sep["makespan"] == 0 and fus["makespan"] == 0:
        speedup = 1.0
    elif fus["makespan"] == 0:
        speedup = 1.0
    else:
        speedup = sep["makespan"] / fus["makespan"]
    
    return {
        "separate": sep,
        "fused": fus,
        "relative_makespan_speedup": speedup,
    }
