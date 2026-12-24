def move(grid: list[str], position: list[int], action: int) -> dict:
    """
    Returns the next position as [row, column] and whether the move was blocked.
    """
    dr = [-1, 0, 1, 0]
    dc = [0, 1, 0, -1]

    r, c = position
    nr = r + dr[action]
    nc = c + dc[action]

    if 0 <= nr < len(grid) and 0 <= nc < len(grid[0]) and grid[nr][nc] != "#":
        return {"position": [int(nr), int(nc)], "blocked": False}
    else:
        return {"position": [int(r), int(c)], "blocked": True}