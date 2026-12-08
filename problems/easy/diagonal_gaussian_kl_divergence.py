import numpy as np

def diagonal_gaussian_kl(mean_p: np.ndarray, log_var_p: np.ndarray, mean_q: np.ndarray, log_var_q: np.ndarray) -> np.ndarray:
    """
    Returns KL(p || q) summed over the last axis, as a float64 array with the leading shape of the inputs.
    """
    mean_p = np.asarray(mean_p, dtype=np.float64)
    log_var_p = np.asarray(log_var_p, dtype=np.float64)
    mean_q = np.asarray(mean_q, dtype=np.float64)
    log_var_q = np.asarray(log_var_q, dtype=np.float64)

    var_p = np.exp(log_var_p)
    var_q = np.exp(log_var_q)

    terms = log_var_q - log_var_p + (var_p + (mean_p - mean_q) ** 2) / var_q - 1.0

    return 0.5 * np.sum(terms, axis=-1)