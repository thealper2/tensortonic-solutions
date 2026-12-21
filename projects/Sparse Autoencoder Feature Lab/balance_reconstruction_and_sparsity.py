import numpy as np

def sae_loss(x: np.ndarray, reconstruction: np.ndarray, features: np.ndarray, l1_coefficient: float) -> dict:
    """
    Returns Python floats under reconstruction, sparsity, and total.
    """
    x = np.asarray(x, dtype=np.float64)
    reconstruction = np.asarray(reconstruction, dtype=np.float64)
    features = np.asarray(features, dtype=np.float64)

    recon_loss = float(np.mean((x - reconstruction) ** 2))
    sparse_loss = float(np.mean(np.sum(np.abs(features), axis=1)))
    total = recon_loss + float(l1_coefficient) * sparse_loss

    return {
        "reconstruction": recon_loss,
        "sparsity": sparse_loss,
        "total": total,
    }