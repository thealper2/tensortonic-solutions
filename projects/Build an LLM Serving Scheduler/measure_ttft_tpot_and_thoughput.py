import math


def serving_metrics(requests: list[dict]) -> dict:
    """
    Returns latency percentiles and throughput for a finished serving run.
    """
    ttfts = []
    tpot_list = []
    tbt_list = []
    e2e_list = []
    total_tokens = 0
    earliest_arrival = None
    latest_token = None
    
    for req in requests:
        arrival = req["arrival_ms"]
        tokens = req["token_ms"]
        
        if earliest_arrival is None or arrival < earliest_arrival:
            earliest_arrival = arrival
        if latest_token is None or tokens[-1] > latest_token:
            latest_token = tokens[-1]
        
        total_tokens += len(tokens)
        
        ttft = tokens[0] - arrival
        ttfts.append(ttft)
        
        e2e = tokens[-1] - arrival
        e2e_list.append(e2e)
        
        n = len(tokens)
        if n >= 2:
            tpot = (tokens[-1] - tokens[0]) / (n - 1)
            tpot_list.append(tpot)
            for j in range(n - 1):
                tbt_list.append(tokens[j + 1] - tokens[j])
    
    def percentile(values, p):
        s = sorted(values)
        m = len(s)
        k = max(1, math.ceil(p / 100.0 * m))
        return float(s[k - 1])
    
    ttft_p50 = percentile(ttfts, 50)
    ttft_p99 = percentile(ttfts, 99)
    e2e_p99 = percentile(e2e_list, 99)
    
    tpot_p50 = percentile(tpot_list, 50) if tpot_list else None
    tbt_p99 = percentile(tbt_list, 99) if tbt_list else None
    
    span_ms = latest_token - earliest_arrival
    span_s = span_ms / 1000.0
    throughput = total_tokens / span_s if span_s > 0 else 0.0
    
    return {
        "ttft_p50": ttft_p50,
        "ttft_p99": ttft_p99,
        "tpot_p50": tpot_p50,
        "tbt_p99": tbt_p99,
        "e2e_p99": e2e_p99,
        "throughput_tok_s": float(throughput),
    }
