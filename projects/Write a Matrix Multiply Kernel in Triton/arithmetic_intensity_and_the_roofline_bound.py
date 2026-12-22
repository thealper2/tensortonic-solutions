def roofline(flops: float, bytes_moved: float, peak_tflops: float, bandwidth_gbps: float) -> dict:
    """
    Returns intensity, ridge, attainable_tflops, bound and time_us for a kernel on a GPU.
    """
    intensity = flops / bytes_moved
    ridge = (peak_tflops * 1e12) / (bandwidth_gbps * 1e9)
    memory_tflops = intensity * bandwidth_gbps / 1000.0
    attainable = min(peak_tflops, memory_tflops)
    bound = "memory" if intensity < ridge else "compute"
    time_us = flops / (attainable * 1e12) * 1e6
    return {
        "intensity": float(intensity),
        "ridge": float(ridge),
        "attainable_tflops": float(attainable),
        "time_us": float(time_us),
        "bound": bound,
    }