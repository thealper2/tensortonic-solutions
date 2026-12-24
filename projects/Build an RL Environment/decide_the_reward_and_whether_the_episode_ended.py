def step_outcome(grid: list[str], position: list[int], steps_taken: int, time_limit: int, goal_reward: float, step_reward: float) -> dict:
    """
    Returns the step's reward and whether the episode terminated or was truncated.
    """
    r, c = position
    terminated = grid[r][c] == "G"
    truncated = (not terminated) and (steps_taken >= time_limit)
    reward = float(goal_reward) if terminated else float(step_reward)
    return {
        "reward": reward,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
    }