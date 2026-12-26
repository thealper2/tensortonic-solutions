def recursive_forecast(history: list[float], lags: list[int], weights: list[float], bias: float, horizon: int) -> list[float]:
    """
    Returns horizon forecasts, made one step at a time and fed back as inputs for the next step.
    """
    values = list(history)
    forecasts = []
    
    for _ in range(horizon):
        t = len(values)
        pred = bias
        for w, lag in zip(weights, lags):
            pred += w * values[t - lag]
        values.append(pred)
        forecasts.append(float(pred))
    
    return forecasts