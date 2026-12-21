import numpy as np

def activation_statistics(features: np.ndarray, threshold: float) -> dict:
    """
    Returns frequency as float64 (F,) and dead_features as a list of Python integers.
    """
    features = np.asarray(features, dtype=np.float64)
    firing = (features > threshold).astype(np.float64)
    frequency = firing.mean(axis=0)
    dead_features = [int(i) for i in np.flatnonzero(frequency == 0.0)]
    return {
        "frequency": frequency.astype(np.float64),
        "dead_features": dead_features,
    }