import numpy as np

def autodiff_gradient_check(leaves: list, operations: list, output_id: str, h: float) -> tuple:
    """
    Returns a tuple of analytic gradients, numerical gradients, and maximum error.
    """
    leaf_values = {leaf["id"]: float(leaf["value"]) for leaf in leaves}
    leaf_order = [leaf["id"] for leaf in leaves]
    op_map = {op["id"]: op for op in operations}
    
    def evaluate(values):
        cache = {}
        visited = set()
        
        def eval_node(node_id):
            if node_id in cache:
                return cache[node_id]
            if node_id in values:
                cache[node_id] = values[node_id]
                return values[node_id]
            op = op_map[node_id]
            if op["op"] == "add":
                val = eval_node(op["parents"][0]) + eval_node(op["parents"][1])
            elif op["op"] == "mul":
                val = eval_node(op["parents"][0]) * eval_node(op["parents"][1])
            elif op["op"] == "tanh":
                val = np.tanh(eval_node(op["parents"][0]))
            cache[node_id] = val
            return val
        
        return eval_node(output_id), cache
    
    out_val, cache = evaluate(leaf_values)
    
    reachable = set()
    stack = [output_id]
    visited_nodes = set()
    while stack:
        nid = stack.pop()
        if nid in visited_nodes:
            continue
        visited_nodes.add(nid)
        if nid in leaf_values:
            reachable.add(nid)
        else:
            op = op_map[nid]
            for p in op["parents"]:
                stack.append(p)
    
    reachable_leaves = [lid for lid in leaf_order if lid in reachable]
    
    grads = {nid: 0.0 for nid in visited_nodes}
    grads[output_id] = 1.0
    
    order = []
    seen = set()
    def postorder(nid):
        if nid in seen:
            return
        seen.add(nid)
        if nid not in leaf_values:
            op = op_map[nid]
            for p in op["parents"]:
                postorder(p)
        order.append(nid)
    postorder(output_id)
    
    for nid in reversed(order):
        g = grads[nid]
        if nid in leaf_values:
            continue
        op = op_map[nid]
        if op["op"] == "add":
            p0, p1 = op["parents"]
            grads[p0] += g
            grads[p1] += g
        elif op["op"] == "mul":
            p0, p1 = op["parents"]
            v0 = cache[p0]
            v1 = cache[p1]
            grads[p0] += g * v1
            grads[p1] += g * v0
        elif op["op"] == "tanh":
            p0 = op["parents"][0]
            t = cache[nid]
            grads[p0] += g * (1.0 - t * t)
    
    analytic = {lid: float(grads[lid]) for lid in reachable_leaves}
    
    numerical = {}
    for lid in reachable_leaves:
        pert_values = dict(leaf_values)
        pert_values[lid] = leaf_values[lid] + h
        pert_out, _ = evaluate(pert_values)
        numerical[lid] = float((pert_out - out_val) / h)
    
    max_diff = 0.0
    for lid in reachable_leaves:
        d = abs(analytic[lid] - numerical[lid])
        if d > max_diff:
            max_diff = d
    
    return analytic, numerical, float(max_diff)
