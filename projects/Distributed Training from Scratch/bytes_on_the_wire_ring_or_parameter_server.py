def all_reduce_cost(num_params: int, bytes_per_value: int, workers: int,
                    bandwidth_gb_s: float, latency_us: float) -> dict:
    """
    Returns the bytes and seconds to combine one step of gradients with a ring and with a parameter server.
    """
    G = num_params * bytes_per_value
    W = workers
    bandwidth = bandwidth_gb_s * 1e9
    latency = latency_us * 1e-6

    ring_bytes = 2 * (W - 1) * G / W
    server_bytes = W * G

    ring_seconds = ring_bytes / bandwidth + 2 * (W - 1) * latency
    server_seconds = (W * G) / bandwidth + 2 * latency

    return {
        "ring_bytes_per_worker": float(ring_bytes),
        "server_bytes": float(server_bytes),
        "ring_seconds": float(ring_seconds),
        "server_seconds": float(server_seconds),
    }