import numpy as np

def temperature_data_mixture(token_counts: list, alpha: int | float, training_budget: int) -> dict:
    """
    Returns a dict: probabilities, expected_tokens, expected_epochs (float64 arrays).
    """
    n = np.asarray(token_counts, dtype=np.float64)
    N = n.shape[0]

    probabilities = np.zeros(N, dtype=np.float64)
    expected_tokens = np.zeros(N, dtype=np.float64)
    expected_epochs = np.zeros(N, dtype=np.float64)

    positive = n > 0
    if not np.any(positive):
        return {
            "probabilities": probabilities,
            "expected_tokens": expected_tokens,
            "expected_epochs": expected_epochs,
        }

    log_n = np.log(n[positive])
    log_max = np.max(log_n)
    log_weights = alpha * (log_n - log_max)
    weights = np.exp(log_weights)
    total = np.sum(weights)
    probs_pos = weights / total

    probabilities[positive] = probs_pos
    expected_tokens[positive] = training_budget * probs_pos
    expected_epochs[positive] = expected_tokens[positive] / n[positive]

    return {
        "probabilities": probabilities,
        "expected_tokens": expected_tokens,
        "expected_epochs": expected_epochs,
    }