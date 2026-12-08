import jax
import jax.numpy as jnp

def masked_mean(x: jax.Array, mask: jax.Array, axis: int) -> jax.Array:
    """
    Returns a float32 array with the shape of x without the given axis, holding the mean of the valid entries.
    """
    x = x.astype(jnp.float32)
    masked = jnp.where(mask, x, 0.0)
    total = jnp.sum(masked, axis=axis)
    count = jnp.sum(mask, axis=axis)
    denom = jnp.maximum(count, 1)
    return total / denom