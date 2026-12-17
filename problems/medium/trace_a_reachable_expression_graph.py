def trace_reachable_graph(nodes: list, output_id: str) -> tuple:
    """
    Returns a tuple of reachable ID and parent-to-child edge lists.
    """
    id_map = {n["id"]: n for n in nodes}

    reachable = set()
    stack = [output_id]
    while stack:
        nid = stack.pop()
        if nid in reachable:
            continue
        reachable.add(nid)
        for p in id_map[nid]["parents"]:
            if p not in reachable:
                stack.append(p)

    reachable_ids = [n["id"] for n in nodes if n["id"] in reachable]

    edges = []
    for n in nodes:
        nid = n["id"]
        if nid not in reachable:
            continue
        for p in n["parents"]:
            if p in reachable:
                edges.append([p, nid])

    return (reachable_ids, edges)