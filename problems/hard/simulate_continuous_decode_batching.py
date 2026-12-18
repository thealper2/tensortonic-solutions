def continuous_batching_scheduler(requests: list, kv_capacity: int) -> list:
    """
    Returns step dictionaries with step, admitted, active, finished, and kv_tokens_in_use.
    """
    if not requests:
        return []

    pending = []
    for idx, r in enumerate(requests):
        pending.append({
            "id": r["id"],
            "arrival_step": int(r["arrival_step"]),
            "prompt_tokens": int(r["prompt_tokens"]),
            "max_new_tokens": int(r["max_new_tokens"]),
            "order": idx,
            "generated": 0,
            "reserved": int(r["prompt_tokens"]) + int(r["max_new_tokens"]),
        })
    pending.sort(key=lambda r: (r["arrival_step"], r["order"]))

    waiting = []
    active = []
    results = []
    reserved_used = 0
    next_arrival_idx = 0
    step = pending[0]["arrival_step"]

    def do_admission(waiting, reserved_used, admitted_order, finished_order):
        new_waiting = []
        for r in waiting:
            if reserved_used + r["reserved"] <= kv_capacity:
                reserved_used += r["reserved"]
                admitted_order.append(r)
                if r["max_new_tokens"] == 0:
                    reserved_used -= r["reserved"]
                    finished_order.append(r)
                else:
                    active.append(r)
            else:
                new_waiting.append(r)
        return new_waiting, reserved_used

    while True:
        while next_arrival_idx < len(pending) and pending[next_arrival_idx]["arrival_step"] <= step:
            waiting.append(pending[next_arrival_idx])
            next_arrival_idx += 1

        if not waiting and not active and next_arrival_idx >= len(pending):
            break
        if not waiting and not active and next_arrival_idx < len(pending):
            step = pending[next_arrival_idx]["arrival_step"]
            continue

        admitted_order = []
        finished_order = []

        waiting, reserved_used = do_admission(waiting, reserved_used, admitted_order, finished_order)

        decode_finished = []
        for r in active:
            r["generated"] += 1
            if r["generated"] >= r["max_new_tokens"]:
                decode_finished.append(r)
        for r in decode_finished:
            active.remove(r)
            reserved_used -= r["reserved"]
            finished_order.append(r)

        waiting, reserved_used = do_admission(waiting, reserved_used, admitted_order, finished_order)

        kv_in_use = sum(r["prompt_tokens"] + r["generated"] for r in active)

        results.append({
            "step": step,
            "admitted": [r["id"] for r in admitted_order],
            "active": [r["id"] for r in active],
            "finished": [r["id"] for r in finished_order],
            "kv_tokens_in_use": kv_in_use,
        })

        step += 1

    return results