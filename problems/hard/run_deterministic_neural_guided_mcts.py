import numpy as np

def neural_guided_mcts(
    root_state: str,
    transitions: dict,
    legal_actions: dict,
    players: dict,
    policy_logits: dict,
    value_predictions: dict,
    terminal_values: dict,
    simulations: int,
    cpuct: float,
    temperature: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns root visit counts, mean values, and policy arrays in legal-action order.
    """
    root_actions = legal_actions[root_state]
    A = len(root_actions)

    N = {}
    W = {}
    Q = {}
    prior = {}
    expanded = set()

    def softmax(logits):
        arr = np.array(logits, dtype=np.float64)
        arr = arr - np.max(arr)
        e = np.exp(arr)
        return e / np.sum(e)

    def expand(state):
        actions = legal_actions[state]
        priors = softmax(policy_logits[state])
        for a, p in zip(actions, priors):
            N[(state, a)] = 0
            W[(state, a)] = 0.0
            Q[(state, a)] = 0.0
            prior[(state, a)] = float(p)
        expanded.add(state)

    def get_child(state, a):
        t = transitions[state]
        if a in t:
            return t[a]
        return t[str(a)]

    def select(state):
        actions = legal_actions[state]
        total_N = sum(N[(state, a)] for a in actions)
        sqrt_total = np.sqrt(total_N)
        best_a = None
        best_score = None
        for a in actions:
            q = Q[(state, a)]
            n = N[(state, a)]
            p = prior[(state, a)]
            u = cpuct * p * sqrt_total / (1 + n)
            score = q + u
            if best_score is None or score > best_score:
                best_score = score
                best_a = a
        return best_a

    expand(root_state)

    for _ in range(simulations):
        path = []
        state = root_state
        leaf_value = None

        while True:
            if state in terminal_values:
                leaf_value = terminal_values[state]
                break
            if state not in expanded:
                expand(state)
                leaf_value = value_predictions[state]
                break
            a = select(state)
            path.append((state, a))
            state = get_child(state, a)

        if state in players:
            leaf_player = players[state]
        elif path:
            leaf_player = players[path[-1][0]]
        else:
            leaf_player = players[root_state]

        for (s, a) in path:
            N[(s, a)] += 1
            parent_player = players[s]
            signed = leaf_value if leaf_player == parent_player else -leaf_value
            W[(s, a)] += signed
            Q[(s, a)] = W[(s, a)] / N[(s, a)]

    visits = np.array([N[(root_state, a)] for a in root_actions], dtype=np.int64)
    mean_values = np.array([Q[(root_state, a)] for a in root_actions], dtype=np.float64)

    if temperature == 0:
        policy = np.zeros(A, dtype=np.float64)
        policy[int(np.argmax(visits))] = 1.0
    else:
        if np.sum(visits) == 0:
            policy = np.ones(A, dtype=np.float64) / A
        else:
            weights = np.power(visits.astype(np.float64), 1.0 / temperature)
            policy = weights / np.sum(weights)

    return (visits, mean_values, policy)