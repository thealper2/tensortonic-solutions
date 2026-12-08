from typing import Any
import jax
import jax.numpy as jnp

def momentum_sgd_step(params: Any, grads: Any, velocity: Any, learning_rate: float, momentum: float) -> tuple:
    """
    Returns a tuple (new_params, new_velocity) of pytrees with the same structure as params.
    """
    new_velocity = jax.tree.map(lambda v, g: momentum * v + g, velocity, grads)
    new_params = jax.tree.map(lambda p, v: p - learning_rate * v, params, new_velocity)
    return new_params, new_velocity