import copy

def backup_mcts_path(path: list, leaf_value: float, leaf_player: int) -> list:
    """
    Returns updated copies of the path records in their original order.
    """
    result = []
    for edge in path:
        rec = copy.deepcopy(edge)
        v = leaf_value if rec["player"] == leaf_player else -leaf_value
        rec["N"] = rec["N"] + 1
        rec["W"] = rec["W"] + v
        rec["Q"] = rec["W"] / rec["N"]
        result.append(rec)
    return result