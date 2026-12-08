import jax
import jax.numpy as jnp

def weighted_histogram(counts: jax.Array, indices: jax.Array, weights: jax.Array) -> jax.Array:
    """
    Returns a new float32 array of shape (K,) holding counts plus every weight added into the bin named by its index, with out-of-range indices ignored.
    """
    K = counts.shape[0]
    counts = counts.astype(jnp.float32)
    indices = indices.astype(jnp.int32)
    weights = weights.astype(jnp.float32)

    valid = (indices >= 0) & (indices < K)
    safe_indices = jnp.where(valid, indices, 0)
    safe_weights = jnp.where(valid, weights, 0.0)

    return counts.at[safe_indices].add(safe_weights)