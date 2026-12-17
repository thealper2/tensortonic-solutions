def cache_aware_prefill_routing(request_token_counts, cached_prefix_lengths, worker_ids, worker_capacities):
    """
    Returns: dictionary containing assignments and worker loads
    """
    n_workers = len(worker_ids)
    assigned_tokens = [0] * n_workers
    uncached_loads = [0] * n_workers

    assignments = []

    for r, req_len in enumerate(request_token_counts):
        prefix_row = cached_prefix_lengths[r]

        best_idx = None
        best_key = None

        for w in range(n_workers):
            if assigned_tokens[w] + req_len > worker_capacities[w]:
                continue

            prefix = prefix_row[w]
            projected_uncached = uncached_loads[w] + (req_len - prefix)
            remaining_capacity = worker_capacities[w] - (assigned_tokens[w] + req_len)

            key = (-prefix, projected_uncached, -remaining_capacity, worker_ids[w])

            if best_key is None or key < best_key:
                best_key = key
                best_idx = w

        if best_idx is None:
            assignments.append(-1)
        else:
            prefix = prefix_row[best_idx]
            assigned_tokens[best_idx] += req_len
            uncached_loads[best_idx] += (req_len - prefix)
            assignments.append(worker_ids[best_idx])

    return {
        "assignments": assignments,
        "worker_uncached_loads": uncached_loads,
    }
