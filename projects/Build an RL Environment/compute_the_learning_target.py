def learning_target(reward: float, next_values: list[float], terminated: bool, discount: float) -> float:
    """
    Returns the value this step's action estimate should move toward.
    """
    if terminated:
        return float(reward)
    return float(reward + discount * max(next_values))