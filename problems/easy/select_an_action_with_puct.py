import numpy as np

def select_puct_action(visits: np.ndarray, total_values: np.ndarray, priors: np.ndarray, legal_mask: np.ndarray, cpuct: float) -> tuple[int, np.ndarray]:
    """
    Returns: a tuple of the Python action index and the float64 score array.
    """
    visits = np.asarray(visits, dtype=np.float64)
    total_values = np.asarray(total_values, dtype=np.float64)
    priors = np.asarray(priors, dtype=np.float64)
    mask = np.asarray(legal_mask, dtype=bool)

    T = visits.sum()

    Q = np.zeros_like(visits)
    nz = visits > 0
    Q[nz] = total_values[nz] / visits[nz]

    bonus = cpuct * priors * np.sqrt(T) / (1.0 + visits)
    scores = Q + bonus

    scores = np.where(mask, scores, -np.inf)

    best = int(np.argmax(scores))
    return best, scores