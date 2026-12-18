def build_expression_graph(leaves: list, operations: list) -> tuple:
    """
    Returns a tuple of the node list and final node ID.
    """
    nodes = []
    values = {}

    for leaf in leaves:
        node = {
            "id": leaf["id"],
            "data": float(leaf["data"]),
            "grad": 0.0,
            "op": "",
            "parents": [],
        }
        nodes.append(node)
        values[leaf["id"]] = node["data"]

    for op in operations:
        left_val = values[op["left"]]
        right_val = values[op["right"]]
        if op["op"] == "+":
            result = left_val + right_val
        else:
            result = left_val * right_val
        node = {
            "id": op["id"],
            "data": float(result),
            "grad": 0.0,
            "op": op["op"],
            "parents": [op["left"], op["right"]],
        }
        nodes.append(node)
        values[op["id"]] = node["data"]

    if operations:
        final_id = operations[-1]["id"]
    else:
        final_id = leaves[-1]["id"]

    return nodes, final_id