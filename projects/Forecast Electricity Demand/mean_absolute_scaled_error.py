def mase(actual: list[float], forecast: list[float], history: list[float], season: int) -> float:
    """
    Returns the mean absolute error of the forecast divided by the seasonal naive error inside history.
    """
    n = len(actual)
    numerator = sum(abs(a - f) for a, f in zip(actual, forecast)) / n
    
    T = len(history)
    m = season
    scaling_pairs = T - m
    scaling_sum = 0.0
    for t in range(m, T):
        scaling_sum += abs(history[t] - history[t - m])
    denominator = scaling_sum / scaling_pairs
    
    return float(numerator / denominator)