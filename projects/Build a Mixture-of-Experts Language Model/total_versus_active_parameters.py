def count_moe_parameters(d_model: int, d_hidden: int, num_experts: int, top_k: int,
                         num_shared: int, segments: int) -> dict:
    """
    Returns {"total": int, "active": int} for one mixture-of-experts layer.
    """
    h = d_hidden // segments
    num_routed = num_experts * segments

    expert_params = 2 * d_model * h + h + d_model
    router_params = d_model * num_routed

    total = (num_routed + num_shared) * expert_params + router_params
    active = (top_k * segments + num_shared) * expert_params + router_params

    return {
        "total": int(total),
        "active": int(active),
    }
