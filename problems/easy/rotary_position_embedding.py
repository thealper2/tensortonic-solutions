import jax
import jax.numpy as jnp

def apply_rope(q: jax.Array, k: jax.Array, positions: jax.Array, base: float) -> dict:
    """
    Returns a dict with keys q and k holding the rotated float32 arrays, same shapes as the inputs.
    """
    T, Hq, D = q.shape
    half = D // 2

    i = jnp.arange(half, dtype=jnp.float32)
    theta = jnp.float32(base) ** (-2.0 * i / D)
    p = positions.astype(jnp.float32)
    angles = p[:, None] * theta[None, :]

    cos = jnp.cos(angles)[:, None, :]
    sin = jnp.sin(angles)[:, None, :]

    def rotate(x):
        x1 = x[..., :half]
        x2 = x[..., half:]
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        return jnp.concatenate([o1, o2], axis=-1)

    return {
        "q": rotate(q.astype(jnp.float32)),
        "k": rotate(k.astype(jnp.float32)),
    }