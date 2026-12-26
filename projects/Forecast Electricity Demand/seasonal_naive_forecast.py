def seasonal_naive(history: list[float], season: int, horizon: int) -> list[float]:
    """
    Returns the next horizon values, each copied from the last observed value at the same point of the season.
    """
    T = len(history)
    forecast = []
    for h in range(1, horizon + 1):
        k = (h - 1) // season
        idx = T + h - season * (k + 1) - 1
        forecast.append(float(history[idx]))
    return forecast