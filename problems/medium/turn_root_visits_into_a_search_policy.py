import numpy as np

def visit_count_policy(
    visits: np.ndarray,
    legal_mask: np.ndarray,
    temperature: float,
    uniform_draw: float | None,
) -> tuple[np.ndarray, int]:
    """
    Returns the float64 policy array and selected action index.
    """
    visits = np.asarray(visits, dtype=np.int64)
    mask = np.asarray(legal_mask, dtype=bool)

    n = visits.shape[0]
    policy = np.zeros(n, dtype=np.float64)

    if temperature == 0:
        legal_idx = np.flatnonzero(mask)
        legal_counts = visits[legal_idx]
        best_pos = int(np.argmax(legal_counts))
        best_action = int(legal_idx[best_pos])
        policy[best_action] = 1.0
        return policy, best_action

    legal_idx = np.flatnonzero(mask)
    legal_counts = visits[legal_idx].astype(np.float64)

    if np.all(legal_counts == 0):
        policy[legal_idx] = 1.0 / len(legal_idx)
    else:
        with np.errstate(divide="ignore"):
            log_counts = np.where(legal_counts > 0, np.log(legal_counts), -np.inf)

        scaled = log_counts / temperature
        max_scaled = np.max(scaled)
        weights = np.exp(scaled - max_scaled)
        weights = np.where(legal_counts > 0, weights, 0.0)
        total = weights.sum()
        policy[legal_idx] = weights / total

    cum = np.cumsum(policy)
    idx = int(np.searchsorted(cum, uniform_draw, side="right"))

    if idx >= n:
        idx = n - 1

    while idx < n and not mask[idx]:
        idx += 1

    if idx >= n:
        idx = int(np.flatnonzero(mask)[-1])

    return policy, int(idx)
