import jax
import jax.numpy as jnp


@jax.jit(static_argnames=("num_heads",))
def per_head_rms_norm(x, num_heads):
    """
    Returns a dict with heads of shape (B, num_heads, T, D // num_heads) and merged of shape (B, T, D), both float32.
    """
    B, T, D = x.shape
    dh = D // num_heads

    heads = x.reshape(B, T, num_heads, dh)
    heads = jnp.swapaxes(heads, 1, 2)

    ms = jnp.mean(heads ** 2, axis=-1, keepdims=True)
    inv = jax.lax.rsqrt(ms + 1e-6)
    normed = heads * inv

    merged = jnp.swapaxes(normed, 1, 2).reshape(B, T, D)
    return {
        "heads": normed.astype(jnp.float32),
        "merged": merged.astype(jnp.float32),
    }
