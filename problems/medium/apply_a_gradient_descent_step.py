import numpy as np

def gradient_descent_step(values: list, gradients: list, learning_rate: float) -> tuple[list, float]:
    """
    Returns a fresh list of updated values and the predicted objective change.
    """
    theta = np.asarray(values, dtype=np.float64)
    g = np.asarray(gradients, dtype=np.float64)

    updated = theta - learning_rate * g
    delta = updated - theta
    predicted_change = float(np.dot(g, delta))

    return ([float(x) for x in updated], predicted_change)
