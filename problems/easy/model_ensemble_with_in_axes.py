import jax
import jax.numpy as jnp

def ensemble_predict(params: dict, x: jax.Array) -> dict:
    """
    Returns a dict with outputs of shape (M, N, O) and mean of shape (N, O), both float32.
    """
    x = x.astype(jnp.float32)
    params_f = jax.tree_util.tree_map(lambda a: a.astype(jnp.float32), params)

    def member_fn(p, x):
        h = jax.nn.relu(x @ p["w1"] + p["b1"])
        return h @ p["w2"] + p["b2"]

    outputs = jax.vmap(member_fn, in_axes=(0, None))(params_f, x)
    return {
        "outputs": outputs,
        "mean": jnp.mean(outputs, axis=0),
    }