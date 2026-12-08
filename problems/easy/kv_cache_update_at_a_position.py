import jax
import jax.numpy as jnp
from jax import lax

def kv_cache_update(key_cache: jax.Array, value_cache: jax.Array, new_keys: jax.Array, new_values: jax.Array, position: jax.Array) -> dict:
    """
    Returns a dict with key_cache and value_cache (same shapes and dtypes as the inputs) and length, an int32 scalar.
    """
    k_dtype = key_cache.dtype
    v_dtype = value_cache.dtype

    new_k = new_keys.astype(k_dtype)
    new_v = new_values.astype(v_dtype)

    new_key_cache = jax.lax.dynamic_update_slice(key_cache, new_k, (0, position, 0, 0))
    new_value_cache = jax.lax.dynamic_update_slice(value_cache, new_v, (0, position, 0, 0))

    length = jnp.int32(position) + jnp.int32(new_keys.shape[1])

    return {
        "key_cache": new_key_cache,
        "value_cache": new_value_cache,
        "length": length,
    }