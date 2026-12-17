import numpy as np

def reverse_mode_autodiff(leaves: list, operations: list, output_id: str) -> tuple:
    """
    Returns a tuple of the float output and a leaf-ID-to-float-gradient dictionary.
    """
    leaf_map = {l["id"]: l for l in leaves}
    op_map = {o["id"]: o for o in operations}

    reachable = set()
    stack = [output_id]
    while stack:
        nid = stack.pop()
        if nid in reachable:
            continue
        reachable.add(nid)
        if nid in op_map:
            for p in op_map[nid]["parents"]:
                if p not in reachable:
                    stack.append(p)

    visited = set()
    order = []

    def dfs(nid):
        if nid in visited:
            return
        visited.add(nid)
        if nid in op_map:
            for p in op_map[nid]["parents"]:
                dfs(p)
        order.append(nid)

    dfs(output_id)

    values = {}
    for leaf in leaves:
        if leaf["id"] in reachable:
            values[leaf["id"]] = float(leaf["value"])

    for nid in order:
        if nid not in op_map:
            continue
        op = op_map[nid]
        parents = op["parents"]
        pvals = [values[p] for p in parents]
        if op["op"] == "add":
            values[nid] = pvals[0] + pvals[1]
        elif op["op"] == "mul":
            values[nid] = pvals[0] * pvals[1]
        elif op["op"] == "tanh":
            values[nid] = float(np.tanh(pvals[0]))

    grad = {nid: 0.0 for nid in order}
    grad[output_id] = 1.0

    for nid in reversed(order):
        if nid not in op_map:
            continue
        op = op_map[nid]
        g = grad[nid]
        parents = op["parents"]
        if op["op"] == "add":
            grad[parents[0]] += g
            grad[parents[1]] += g
        elif op["op"] == "mul":
            a, b = parents
            grad[a] += g * values[b]
            grad[b] += g * values[a]
        elif op["op"] == "tanh":
            p = parents[0]
            t = values[nid]
            grad[p] += g * (1.0 - t * t)

    output_value = float(values[output_id])

    leaf_grads = {}
    for leaf in leaves:
        lid = leaf["id"]
        if lid in reachable:
            leaf_grads[lid] = float(grad[lid])

    return (output_value, leaf_grads)