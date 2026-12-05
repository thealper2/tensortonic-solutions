import numpy as np

def go_group_liberties(board: list, row: int, col: int) -> tuple:
    """
    Returns: a tuple of two sorted coordinate lists: group and liberties.
    """
    grid = np.array(board)
    color = grid[row, col]

    group = []
    seen = set()
    stack = [(row, col)]
    liberties = set()

    n_rows, n_cols = grid.shape

    while stack:
        r, c = stack.pop()
        if (r, c) in seen:
            continue
        if r < 0 or r >= n_rows or c < 0 or c >= n_cols:
            continue
        if grid[r, c] != color:
            continue

        seen.add((r, c))
        group.append([r, c])

        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < n_rows and 0 <= nc < n_cols:
                if grid[nr, nc] == 0:
                    liberties.add((nr, nc))
                elif grid[nr, nc] == color and (nr, nc) not in seen:
                    stack.append((nr, nc))

    group.sort()
    liberties_sorted = [list(p) for p in sorted(liberties)]

    return (group, liberties_sorted)