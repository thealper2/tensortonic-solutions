def summarize_runs(runs: list[dict]) -> dict:
    """
    Returns the success rate, average steps of successful runs, and the interquartile mean of returns.
    """
    n = len(runs)
    successes = [r for r in runs if r["reached_goal"]]

    success_rate = len(successes) / n

    if successes:
        mean_steps = sum(r["steps"] for r in successes) / len(successes)
    else:
        mean_steps = None

    returns = sorted(r["return"] for r in runs)
    k = n // 4
    trimmed = returns[k:n - k] if k > 0 else returns
    iqm = sum(trimmed) / len(trimmed)

    return {
        "success_rate": float(success_rate),
        "mean_steps_when_successful": float(mean_steps) if mean_steps is not None else None,
        "iqm_return": float(iqm),
    }