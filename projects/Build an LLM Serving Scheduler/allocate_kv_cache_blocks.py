import math


def run_block_allocator(num_blocks: int, block_size: int, operations: list[list]) -> dict:
    """
    Replays append and free operations on a paged KV cache and returns what happened.
    """
    free = list(range(num_blocks))
    requests = {}
    results = []

    for op in operations:
        if op[0] == "append":
            rid = op[1]
            n = op[2]
            if rid not in requests:
                requests[rid] = {"tokens": 0, "blocks": []}
            req = requests[rid]
            new_tokens = req["tokens"] + n
            needed_blocks = math.ceil(new_tokens / block_size)
            current_blocks = len(req["blocks"])
            missing = needed_blocks - current_blocks
            if missing <= 0:
                req["tokens"] = new_tokens
                results.append("ok")
                continue
            if len(free) >= missing:
                allocated = free[:missing]
                free = free[missing:]
                req["blocks"].extend(allocated)
                req["tokens"] = new_tokens
                results.append("ok")
            else:
                results.append("out_of_memory")
        elif op[0] == "free":
            rid = op[1]
            if rid in requests:
                req = requests[rid]
                free.extend(req["blocks"])
                free.sort()
                del requests[rid]
            results.append("ok")

    block_tables = {}
    for rid, req in requests.items():
        if req["blocks"]:
            block_tables[rid] = list(req["blocks"])

    return {
        "results": results,
        "block_tables": block_tables,
        "free_blocks": len(free),
    }