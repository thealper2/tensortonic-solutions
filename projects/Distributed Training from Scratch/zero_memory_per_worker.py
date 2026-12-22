def zero_memory(num_params: int, workers: int, stage: int, param_bytes: int, grad_bytes: int,
                optimizer_bytes: int, memory_bytes: int) -> dict:
    """
    Returns the model-state memory per worker for a ZeRO stage, the numbers each worker communicates per step,
    and the smallest stage that fits in memory_bytes.
    """
    def sizes_for(st):
        params = float(num_params * param_bytes) / (workers if st >= 3 else 1)
        grads = float(num_params * grad_bytes) / (workers if st >= 2 else 1)
        optimizer = float(num_params * optimizer_bytes) / (workers if st >= 1 else 1)
        return params, grads, optimizer

    params, grads, optimizer = sizes_for(stage)
    total = params + grads + optimizer

    if stage == 3:
        comm_elements = 3.0 * (workers - 1) / workers * num_params
    else:
        comm_elements = 2.0 * (workers - 1) / workers * num_params

    smallest_fitting_stage = -1
    for s in range(4):
        p, g, o = sizes_for(s)
        if p + g + o <= memory_bytes:
            smallest_fitting_stage = s
            break

    return {
        "params": float(params),
        "grads": float(grads),
        "optimizer": float(optimizer),
        "total": float(total),
        "comm_elements": float(comm_elements),
        "smallest_fitting_stage": int(smallest_fitting_stage),
    }