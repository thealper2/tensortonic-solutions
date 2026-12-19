import numpy as np

def tromp_taylor_result(board: list, komi: float, consecutive_passes: int, move_count: int) -> tuple:
    """
    Returns: a tuple: terminal, Black score, White score, winner; unfinished scores and winner are None.
    """
    n = len(board)
    area = n * n
    
    terminal = (consecutive_passes >= 2) or (move_count >= 2 * area)
    if not terminal:
        return (False, None, None, None)
    
    arr = np.array(board, dtype=np.int64)
    
    black_stones = int(np.count_nonzero(arr == 1))
    white_stones = int(np.count_nonzero(arr == -1))
    
    visited = np.zeros((n, n), dtype=bool)
    
    black_territory = 0
    white_territory = 0
    
    for i in range(n):
        for j in range(n):
            if arr[i, j] != 0 or visited[i, j]:
                continue
            stack = [(i, j)]
            visited[i, j] = True
            region = []
            boundary = set()
            while stack:
                ci, cj = stack.pop()
                region.append((ci, cj))
                for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ni, nj = ci + di, cj + dj
                    if 0 <= ni < n and 0 <= nj < n:
                        v = arr[ni, nj]
                        if v == 0:
                            if not visited[ni, nj]:
                                visited[ni, nj] = True
                                stack.append((ni, nj))
                        else:
                            boundary.add(int(v))
            if boundary == {1}:
                black_territory += len(region)
            elif boundary == {-1}:
                white_territory += len(region)
    
    black_score = float(black_stones + black_territory)
    white_score = float(white_stones + white_territory + komi)
    
    if black_score > white_score:
        winner = 1
    elif white_score > black_score:
        winner = -1
    else:
        winner = 0
    
    return (True, black_score, white_score, winner)