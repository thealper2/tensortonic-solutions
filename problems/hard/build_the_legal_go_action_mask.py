import numpy as np

def legal_go_action_mask(board: list, player: int, seen_positions: list, consecutive_passes: int, move_count: int) -> np.ndarray:
    """
    Returns: a Boolean NumPy array of legality flags, with pass last.
    """
    grid = np.array(board, dtype=int)
    n = grid.shape[0]
    pass_action = n * n
    seen = [np.array(p, dtype=int) for p in seen_positions]

    result = np.zeros(pass_action + 1, dtype=bool)

    terminal = consecutive_passes >= 2 or move_count >= 2 * n * n
    if terminal:
        return result

    result[pass_action] = True

    def group_and_liberties(g, sr, sc):
        color = g[sr, sc]
        stack = [(sr, sc)]
        stones = {(sr, sc)}
        liberties = set()
        while stack:
            x, y = stack.pop()
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < n and 0 <= ny < n:
                    if g[nx, ny] == 0:
                        liberties.add((nx, ny))
                    elif g[nx, ny] == color and (nx, ny) not in stones:
                        stones.add((nx, ny))
                        stack.append((nx, ny))
        return stones, liberties

    opp = -player

    for action in range(pass_action):
        r, c = divmod(action, n)
        if grid[r, c] != 0:
            continue

        g = grid.copy()
        g[r, c] = player

        checked = set()
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nx, ny = r + dx, c + dy
            if 0 <= nx < n and 0 <= ny < n and g[nx, ny] == opp and (nx, ny) not in checked:
                stones, libs = group_and_liberties(g, nx, ny)
                checked |= stones
                if len(libs) == 0:
                    for sx, sy in stones:
                        g[sx, sy] = 0

        own_stones, own_libs = group_and_liberties(g, r, c)
        if len(own_libs) == 0:
            continue

        ko = False
        for sp in seen:
            if np.array_equal(g, sp):
                ko = True
                break
        if ko:
            continue

        result[action] = True

    return result