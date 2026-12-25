def run_simulations(children: list, priors: list, values: list, simulations: int, c_puct: float) -> dict:
    """
    Runs PUCT simulations from position 0 and returns the visit count and value sum of every position.
    """
    n = len(children)
    visits = [0] * n
    value_sums = [0.0] * n
    expanded = [False] * n

    def select_move(s):
        best_c = None
        best_score = None
        for c in children[s]:
            n_c = visits[c]
            q = value_sums[c] / n_c if n_c > 0 else 0.0
            u = c_puct * priors[c] * math.sqrt(visits[s]) / (1 + n_c)
            score = q + u
            if best_score is None or score > best_score:
                best_score = score
                best_c = c
        return best_c

    for _ in range(simulations):
        path = []
        s = 0
        while True:
            path.append(s)
            if not expanded[s]:
                # Expand if has children
                if len(children[s]) > 0:
                    expanded[s] = True
                break
            if len(children[s]) == 0:
                break
            c = select_move(s)
            s = c

        v = values[s]
        for node in reversed(path):
            v = -v
            visits[node] += 1
            value_sums[node] += v

    return {"visits": visits, "value_sums": value_sums}