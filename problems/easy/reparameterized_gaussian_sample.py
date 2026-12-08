import numpy as np

def reparameterized_sample(mean: np.ndarray, log_variance: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """
    Returns the reparameterized samples as a float64 array with the broadcast shape of the inputs.
    """
    mean = np.asarray(mean, dtype=np.float64)
    log_variance = np.asarray(log_variance, dtype=np.float64)
    noise = np.asarray(noise, dtype=np.float64)

    std = np.exp(0.5 * log_variance)
    return mean + std * noise
