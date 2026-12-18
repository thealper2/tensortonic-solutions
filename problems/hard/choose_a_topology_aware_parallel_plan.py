def topology_aware_parallel_plan(
    num_gpus: int, gpus_per_node: int, model_state_bytes: int,
    activation_bytes_per_sample: int, global_batch_size: int,
    sequence_length: int, memory_per_gpu: int, min_context_parallel: int,
) -> dict | None:
    """
    Returns the best feasible plan dict, or None if no plan fits.
    """
    G = num_gpus
    S = model_state_bytes
    A = activation_bytes_per_sample
    B = global_batch_size
    L = sequence_length

    best = None
    best_key = None

    for d in range(1, G + 1):
        if G % d != 0:
            continue
        if B % d != 0:
            continue
        rest = G // d
        for t in range(1, rest + 1):
            if rest % t != 0:
                continue
            rest2 = rest // t
            for p in range(1, rest2 + 1):
                if rest2 % p != 0:
                    continue
                c = rest2 // p
                # Constraints
                if c < min_context_parallel:
                    continue
                if L % c != 0:
                    continue
                if t * c > gpus_per_node:
                    continue

                Ms = -(-S // (t * p))
                Ma = -(-(A * (B // d)) // (t * c))
                mem = Ms + Ma
                if mem > memory_per_gpu:
                    continue

                I_out = 2.0 * Ms * (d - 1) / d + float(Ma) * (p - 1) / p
                I_in = 2.0 * Ma * ((t - 1) / t + (c - 1) / c)

                key = (I_out, I_in, p, -d, t, c)
                if best_key is None or key < best_key:
                    best_key = key
                    best = {
                        "data_parallel": int(d),
                        "tensor_parallel": int(t),
                        "pipeline_parallel": int(p),
                        "context_parallel": int(c),
                        "estimated_memory_bytes": int(mem),
                        "inter_node_bytes": float(I_out),
                        "intra_node_bytes": float(I_in),
                    }

    return best
