import numpy as np

def apply_go_symmetry(
    state_planes: np.ndarray,
    policy: np.ndarray,
    value: float,
    transform_id: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Returns transformed state and policy arrays, followed by the unchanged value.
    """
    C, n, _ = state_planes.shape
    board_len = n * n
    
    board_policy = policy[:board_len].reshape(n, n).copy()
    pass_policy = policy[board_len:]
    
    state = state_planes.copy()
    
    if transform_id >= 4:
        state = np.flip(state, axis=-1)
        board_policy = np.flip(board_policy, axis=-1)
        rotation = transform_id - 4
    else:
        rotation = transform_id
    
    k = rotation % 4
    if k > 0:
        state = np.rot90(state, k=k, axes=(-2, -1))
        board_policy = np.rot90(board_policy, k=k)
    
    state = np.ascontiguousarray(state).copy()
    board_policy = np.ascontiguousarray(board_policy).copy()
    
    new_policy = np.concatenate([board_policy.reshape(-1), pass_policy])
    
    return (state, new_policy, value)
