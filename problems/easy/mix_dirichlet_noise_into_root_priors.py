import numpy as np

def mix_root_dirichlet_noise(
    priors: np.ndarray,
    noise: np.ndarray,
    legal_mask: np.ndarray,
    epsilon: float,
) -> np.ndarray:
    """
    Returns the mixed float64 prior array in the original action order.
    """
    priors = np.asarray(priors, dtype=np.float64)
    noise = np.asarray(noise, dtype=np.float64)
    mask = np.asarray(legal_mask, dtype=bool)

    result = np.zeros_like(priors)

    legal_priors = priors[mask]
    legal_noise = noise[mask]

    p_hat = legal_priors / legal_priors.sum()
    n_hat = legal_noise / legal_noise.sum()

    mixed = (1 - epsilon) * p_hat + epsilon * n_hat
    result[mask] = mixed

    return result