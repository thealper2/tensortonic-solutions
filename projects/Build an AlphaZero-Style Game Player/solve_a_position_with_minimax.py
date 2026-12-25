def solve_position(board: list) -> dict:
    """
    Returns the minimax value of the position for the player to move, and every move that achieves it.
    """
    LINES = [
        (0, 1, 2), (3, 4, 5), (6, 7, 8),
        (0, 3, 6), (1, 4, 7), (2, 5, 8),
        (0, 4, 8), (2, 4, 6),
    ]

    def winner(b):
        for a, c, d in LINES:
            if b[a] != 0 and b[a] == b[c] == b[d]:
                return b[a]
        return None

    memo = {}

    def negamax(b, player):
        key = tuple(b)
        if key in memo:
            return memo[key]

        w = winner(b)
        if w is not None:
            val = -1
            memo[key] = val
            return val

        if 0 not in b:
            memo[key] = 0
            return 0

        best = -2
        for i in range(9):
            if b[i] == 0:
                b[i] = player
                v = -negamax(b, -player)
                b[i] = 0
                if v > best:
                    best = v

        memo[key] = best
        return best

    b = list(board)

    count_x = b.count(1)
    count_o = b.count(-1)
    player = 1 if count_x == count_o else -1

    w = winner(b)
    if w is not None:
        return {"value": -1, "best_moves": []}
    if 0 not in b:
        return {"value": 0, "best_moves": []}

    move_values = []
    for i in range(9):
        if b[i] == 0:
            b[i] = player
            v = -negamax(b, -player)
            b[i] = 0
            move_values.append((i, v))

    best_val = max(v for _, v in move_values)
    best_moves = [i for i, v in move_values if v == best_val]

    return {"value": int(best_val), "best_moves": best_moves}