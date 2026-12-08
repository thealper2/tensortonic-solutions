import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec

def shard_layout(x: jax.Array, mesh_shape: tuple, axis_names: tuple, spec: PartitionSpec) -> dict:
    """
    Returns a dict with array (x placed on the mesh with spec), and shard_shape and shard_start, int32 arrays of shape (8, x.ndim) with one row per device id.
    """
    mesh = jax.make_mesh(tuple(mesh_shape), tuple(axis_names))
    sharding = NamedSharding(mesh, PartitionSpec(*spec))
    y = jax.device_put(x, sharding)

    ndim = x.ndim
    shard_shape = jnp.zeros((8, ndim), dtype=jnp.int32)
    shard_start = jnp.zeros((8, ndim), dtype=jnp.int32)

    shard_shape_l = [[0] * ndim for _ in range(8)]
    shard_start_l = [[0] * ndim for _ in range(8)]

    for s in y.addressable_shards:
        d = s.device.id
        idx = s.index
        shape_row = []
        start_row = []
        for dim in range(ndim):
            sl = idx[dim]
            start, stop, _ = sl.indices(x.shape[dim])
            shape_row.append(stop - start)
            start_row.append(start)
        shard_shape_l[d] = shape_row
        shard_start_l[d] = start_row

    shard_shape = jnp.array(shard_shape_l, dtype=jnp.int32)
    shard_start = jnp.array(shard_start_l, dtype=jnp.int32)

    return {
        "array": y,
        "shard_shape": shard_shape,
        "shard_start": shard_start,
    }