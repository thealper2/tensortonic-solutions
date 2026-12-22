def plan_step(running: list[dict], waiting: list[dict], max_batch: int, token_budget: int, chunked: bool) -> dict:
    """
    Returns {request id: tokens to process} for one continuous batching step.
    """
    plan = {}
    count = 0
    tokens_used = 0
    
    for req in running:
        if req["prompt_left"] == 0:
            plan[req["id"]] = 1
            count += 1
            tokens_used += 1
    
    tokens_left = token_budget - tokens_used
    
    if chunked:
        for req in running:
            if req["prompt_left"] > 0 and tokens_left > 0:
                chunk = min(req["prompt_left"], tokens_left)
                plan[req["id"]] = chunk
                count += 1
                tokens_left -= chunk
    
    for req in waiting:
        if count >= max_batch or tokens_left <= 0:
            break
        if chunked:
            chunk = min(req["prompt_left"], tokens_left)
            plan[req["id"]] = chunk
            count += 1
            tokens_left -= chunk
        else:
            if req["prompt_left"] <= tokens_left:
                plan[req["id"]] = req["prompt_left"]
                count += 1
                tokens_left -= req["prompt_left"]
            else:
                break
    
    return plan