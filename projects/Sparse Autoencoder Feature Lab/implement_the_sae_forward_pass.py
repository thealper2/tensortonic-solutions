import numpy as np

def sae_forward(x: np.ndarray, w_enc: np.ndarray, b_enc: np.ndarray, w_dec: np.ndarray, b_dec: np.ndarray) -> dict:
    """
    Returns float64 arrays under features (N, F) and reconstruction (N, D).
    """
    x = np.asarray(x, dtype=np.float64)
    w_enc = np.asarray(w_enc, dtype=np.float64)
    b_enc = np.asarray(b_enc, dtype=np.float64)
    w_dec = np.asarray(w_dec, dtype=np.float64)
    b_dec = np.asarray(b_dec, dtype=np.float64)

    centered = x - b_dec
    pre_activation = centered @ w_enc + b_enc
    features = np.maximum(0.0, pre_activation)
    reconstruction = features @ w_dec + b_dec

    return {
        "features": features.astype(np.float64),
        "reconstruction": reconstruction.astype(np.float64),
    }