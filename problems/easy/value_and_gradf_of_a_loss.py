import jax
import jax.numpy as jnp

def logistic_value_and_grad(params: dict, x: jax.Array, y: jax.Array, l2: float) -> dict:
    """
    Returns a dict with the float32 scalar loss and a grads dict with keys w and b.
    """
    x = x.astype(jnp.float32)
    y = y.astype(jnp.float32)
    l2 = jnp.float32(l2)

    def loss_fn(params):
        w = params["w"].astype(jnp.float32)
        b = params["b"].astype(jnp.float32)
        z = x @ w + b
        data_loss = jnp.mean(jax.nn.softplus(z) - y * z)
        penalty = l2 / 2.0 * jnp.sum(w * w)
        return data_loss + penalty

    loss, grads = jax.value_and_grad(loss_fn)(params)

    return {
        "loss": jnp.float32(loss),
        "grads": {
            "w": grads["w"].astype(jnp.float32),
            "b": jnp.float32(grads["b"]),
        }
    }