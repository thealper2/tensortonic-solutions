import numpy as np

def initialize_mcts_edges(policy_logits: np.ndarray, legal_mask: np.ndarray) -> dict:
    """
    Returns: N as an int64 array; W, Q, and P as float64 arrays in a dictionary.
    """
    logits = np.asarray(policy_logits, dtype=np.float64)
    mask = np.asarray(legal_mask, dtype=bool)

    n = logits.shape[0]
    N = np.zeros(n, dtype=np.int64)
    W = np.zeros(n, dtype=np.float64)
    Q = np.zeros(n, dtype=np.float64)
    P = np.zeros(n, dtype=np.float64)

    legal_idx = np.flatnonzero(mask)
    legal_logits = logits[legal_idx]
    m = np.max(legal_logits)
    exp_vals = np.exp(legal_logits - m)
    probs = exp_vals / np.sum(exp_vals)

    P[legal_idx] = probs

    return {'N': N, 'W': W, 'Q': Q, 'P': P}