def lag_matrix(series: list[float], lags: list[int], horizon: int) -> dict:
    """
    Returns the forecast origins, their lag features X and their targets Y.
    """
    n = len(series)
    max_lag = max(lags)
    first_origin = max_lag
    last_origin = n - horizon
    
    origins = []
    X = []
    Y = []
    
    if first_origin <= last_origin:
        for t in range(first_origin, last_origin + 1):
            origins.append(t)
            X.append([float(series[t - lag]) for lag in lags])
            Y.append([float(series[t + h]) for h in range(horizon)])
    
    return {"origins": origins, "X": X, "Y": Y}