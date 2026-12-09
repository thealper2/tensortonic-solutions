import numpy as np

def resolve_go_action(board: list, player: int, action: int, consecutive_passes: int, move_count: int) -> tuple:
    """
    Returns: a tuple: next board, player, captures, consecutive passes, move count, terminal.
    """
    grid = np.array(board, dtype=int)
    n = grid.shape[0]
    pass_action = n * n

    if action == pass_action:
        next_board = grid.copy()
        captured = 0
        next_passes = consecutive_passes + 1
        next_player = -player
        next_moves = move_count + 1
        terminal = next_passes >= 2 or next_moves >= 2 * (n * n)
        return (next_board, next_player, captured, next_passes, next_moves, terminal)

    r, c = divmod(action, n)
    grid[r, c] = player

    opp = -player

    def group_and_liberties(sr, sc):
        color = grid[sr, sc]
        stack = [(sr, sc)]
        seen = {(sr, sc)}
        liberties = set()
        while stack:
            x, y = stack.pop()
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < n and 0 <= ny < n:
                    if grid[nx, ny] == 0:
                        liberties.add((nx, ny))
                    elif grid[nx, ny] == color and (nx, ny) not in seen:
                        seen.add((nx, ny))
                        stack.append((nx, ny))
        return seen, liberties

    captured = 0
    checked = set()
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nx, ny = r + dx, c + dy
        if 0 <= nx < n and 0 <= ny < n and grid[nx, ny] == opp and (nx, ny) not in checked:
            stones, libs = group_and_liberties(nx, ny)
            checked |= stones
            if len(libs) == 0:
                for sx, sy in stones:
                    grid[sx, sy] = 0
                captured += len(stones)

    next_player = -player
    next_passes = 0
    next_moves = move_count + 1
    terminal = next_passes >= 2 or next_moves >= 2 * (n * n)

    return (grid, next_player, captured, next_passes, next_moves, terminal)
