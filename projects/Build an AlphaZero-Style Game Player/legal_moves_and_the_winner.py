def game_status(board: list, size: int, k: int) -> dict:
    """
    Returns the legal moves and the winner of a k-in-a-row position on a size x size board.
    """
    directions = [(0, 1), (1, 0), (1, 1), (1, -1)]

    def check_line(r, c, dr, dc, player):
        for step in range(k):
            rr = r + dr * step
            cc = c + dc * step
            if not (0 <= rr < size and 0 <= cc < size):
                return False
            if board[rr * size + cc] != player:
                return False
        return True

    winner = None
    for player in (1, -1):
        found = False
        for r in range(size):
            for c in range(size):
                if board[r * size + c] != player:
                    continue
                for dr, dc in directions:
                    if check_line(r, c, dr, dc, player):
                        found = True
                        break
                if found:
                    break
            if found:
                break
        if found:
            winner = player
            break

    if winner is not None:
        return {"legal_moves": [], "winner": winner}

    legal = [i for i in range(size * size) if board[i] == 0]
    if not legal:
        return {"legal_moves": [], "winner": 0}

    return {"legal_moves": legal, "winner": None}